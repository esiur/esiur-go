package ep

import (
	"context"
	"fmt"
	"strings"

	"github.com/esiur/esiur-go/data"
)

// Rows of a ragged property (docs/tensor-ragged.md, "Region updates and region writes"). The
// rows [a, b) of dimension 0 are one run of the values tensor's first dimension, computed from
// the offsets the proxy holds; GetRows and SetRows tie the run to those offsets.

// RowsRetries is how many reads GetRows makes at most: it fails when the offsets change under the
// third, as under the first two.
const RowsRetries = 3

// heldRows is the rows a ragged property has as this proxy holds it: the shape and offsets of the
// head of an unloaded or loading property, or of the loaded copy, which is loaded when it can
// answer a read itself.
type heldRows struct {
	shape   []int
	offsets [][]uint32
	element data.TruIdentifier
	loaded  data.AnyRaggedTensor
}

// rowsOfLocked is the rows of property p, or the refusal of a property that is not ragged, named
// as the region messages name it.
func (r *RemoteResource) rowsOfLocked(p *data.PropertyDefInfo) (heldRows, error) {
	index := p.Index
	head := r.heads[index]
	value := r.values[index]
	if head != nil && head.Ragged != nil {
		return heldRows{shape: head.Ragged.Descriptor.Sizes, offsets: head.Ragged.Offsets, element: head.Element}, nil
	}
	if ragged := data.AsRagged(value); head == nil && ragged != nil {
		held := heldRows{shape: ragged.Type().Sizes, offsets: ragged.OffsetLists(), element: ragged.Type().Element}
		if r.loads[index] == nil {
			held.loaded = ragged
		}
		return held, nil
	}
	_, declaredRagged := p.ValueType.(data.RaggedType)
	description := ""
	switch tensor := data.AsTensor(value); {
	case head != nil:
		description = head.String()
	case tensor != nil:
		description = tensor.String()
	case !declaredRagged && p.ValueType != nil:
		description = p.ValueType.WithNullable(false).String()
	}
	if description == "" {
		return heldRows{}, fmt.Errorf("Property `%s` holds no ragged value to take rows of.", p.Name)
	}
	return heldRows{}, fmt.Errorf("Property `%s` is %s and has no rows.", p.Name, description)
}

// checkRows refuses rows that do not exist: a negative first or count, or first + count above
// the row count.
func checkRows(name string, rowCount, first, count int, doing string) error {
	if first < 0 || count < 0 || first > rowCount-count {
		return fmt.Errorf("Property `%s` has %d rows; %s %d rows from row %d.", name, rowCount, doing, count, first)
	}
	return nil
}

// tellResynchronizedLocked ends the waits for the whole state: merged is whether it arrived.
func (r *RemoteResource) tellResynchronizedLocked(merged bool) {
	for _, done := range r.resynchronized {
		done <- merged
	}
	r.resynchronized = nil
}

// resynchronizeProperty asks for the whole state, as for a property this proxy cannot trust, and
// returns once it has been merged (true) or could not be had (false).
func (r *RemoteResource) resynchronizeProperty(ctx context.Context, index int, discarded uint64) (bool, error) {
	done := make(chan bool, 1)
	r.mu.Lock()
	r.resynchronized = append(r.resynchronized, done)
	r.requestResynchronizationLocked(index, discarded)
	r.mu.Unlock()
	select {
	case merged := <-done:
		return merged, nil
	case <-ctx.Done():
		r.mu.Lock()
		for k, c := range r.resynchronized {
			if c == done {
				r.resynchronized = append(r.resynchronized[:k:k], r.resynchronized[k+1:]...)
				break
			}
		}
		r.mu.Unlock()
		return false, ctx.Err()
	}
}

// rowsRead is the outcome of one read of a run, judged in the order of the notifications of
// the connection.
type rowsRead struct {
	values data.AnyTensor
	err    error
	// moved: a whole value or a head arrived since the run was computed.
	moved bool
	// missed: the proxy holds another revision than the one read, or does not trust its copy.
	missed    bool
	age, held uint64
}

// GetRows reads rows first to first+count of a ragged property, as a ragged value of those rows
// with its offsets rebased to 0 (a *data.RaggedTensor[E]). The rows are one run of the values
// tensor, computed from the offsets the proxy holds and read with GetPropertyRegion; a loaded
// copy answers itself. When a whole value or a head arrives while the run is read, whether the
// read succeeds or fails, the offsets may have changed and the run is computed and read again.
// When the reply's age is not the age the proxy holds, or the property cannot be trusted, the
// proxy has missed a value: the whole state is asked for and the run read again. At most
// RowsRetries reads are made.
//
// What can be checked here is refused before anything is sent: a property that is not ragged,
// rows that do not exist.
func (r *RemoteResource) GetRows(ctx context.Context, name string, first, count int) (data.AnyRaggedTensor, error) {
	if _, err := r.property(name); err != nil {
		return nil, err
	}
	for changes := 0; ; changes++ {
		p, err := r.property(name)
		if err != nil {
			return nil, err
		}
		index := p.Index
		r.mu.Lock()
		rows, err := r.rowsOfLocked(p)
		if err == nil {
			err = checkRows(p.Name, rows.shape[0], first, count, "GetRows cannot read")
		}
		if err != nil {
			r.mu.Unlock()
			return nil, err
		}
		if rows.loaded != nil {
			// Copied while no update is applied to the copy.
			result, err := rows.loaded.Rows(first, count)
			r.mu.Unlock()
			return result, err
		}
		counter := r.offsetsCounters[index]
		beforeRead := r.beforeRowsRead
		r.mu.Unlock()

		offset, size, rebased := data.RaggedRowsRegion(rows.shape, rows.offsets, first, count)
		shape := append([]int{count}, rows.shape[1:]...)
		descriptor := data.RaggedType{Element: rows.element, Sizes: shape}
		// Nothing to read: no rows, or rows without elements.
		if count == 0 || size[0] == 0 {
			values, err := data.NewZeroTensor(rows.element, size)
			if err != nil {
				return nil, err
			}
			return data.RaggedOf(descriptor, rebased, values)
		}

		if beforeRead != nil {
			beforeRead()
		}
		done := make(chan rowsRead, 1)
		err = r.conn.getPropertyRegion(r.instanceID, index, offset, size, func(age uint64, region data.AnyTensor, err error) {
			// In the order of the notifications: every one up to the reply's age has arrived.
			r.mu.Lock()
			defer r.mu.Unlock()
			read := rowsRead{values: region, err: err, age: age, held: r.ages[index]}
			read.moved = r.offsetsCounters[index] != counter
			if err == nil && !read.moved {
				_, untrusted := r.unsynchronized[index]
				read.missed = untrusted || age != read.held
			}
			done <- read
		})
		if err != nil {
			return nil, err
		}
		var read rowsRead
		select {
		case read = <-done:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		changed := func() error {
			return fmt.Errorf("The rows of `%s` changed %d times while they were read.", p.Name, RowsRetries)
		}
		switch {
		case read.moved:
			// A run of offsets that changed may be outside the values tensor the node now has.
			if changes+1 >= RowsRetries {
				return nil, changed()
			}
			continue
		case read.err != nil:
			return nil, read.err
		case read.missed:
			missed := fmt.Errorf("The rows of `%s` cannot be read: the node has revision %d of the property and this proxy holds revision %d.",
				p.Name, read.age, read.held)
			if changes+1 >= RowsRetries {
				return nil, missed
			}
			merged, err := r.resynchronizeProperty(ctx, index, read.age)
			if err != nil {
				return nil, err
			}
			if !merged {
				r.mu.Lock()
				held := r.ages[index]
				r.mu.Unlock()
				return nil, fmt.Errorf("The rows of `%s` cannot be read: the node has revision %d of the property and this proxy holds revision %d.",
					p.Name, read.age, held)
			}
			continue
		}
		return data.RaggedOf(descriptor, rebased, read.values)
	}
}

// SetRows writes rows from row first of a ragged property whose lengths equal the ones it has:
// rows is compared with the offsets the proxy holds and sent as one region of the values tensor
// with Base the age the proxy holds, so a change it has not seen yet makes the write fail with
// core.RevisionConflict instead of landing in other rows. It returns the revision the write was
// given. rows is a ragged value of the property's element type whose shape is the property's
// with the first size the number of rows given (data.RaggedFromRows builds one from slices).
//
// What can be checked here is refused before anything is sent: a property that is not ragged,
// rows that do not exist, parts that do not make a ragged value, rows of another type or whose
// lengths differ.
func (r *RemoteResource) SetRows(ctx context.Context, name string, first int, rows data.AnyRaggedTensor) (uint64, error) {
	p, err := r.property(name)
	if err != nil {
		return 0, err
	}
	index := p.Index
	r.mu.Lock()
	held, err := r.rowsOfLocked(p)
	age := r.ages[index]
	r.mu.Unlock()
	if err != nil {
		return 0, err
	}
	if rows == nil || data.AsRagged(rows) == nil {
		return 0, fmt.Errorf("SetRows writes a ragged value; it was given %T.", rows)
	}
	// Parts that do not make a ragged value would be written by the size of their values tensor,
	// not by the run their offsets give.
	if err := rows.Validate(); err != nil {
		return 0, err
	}
	count := rows.RowCount()
	if err := checkRows(p.Name, held.shape[0], first, count, "SetRows cannot write"); err != nil {
		return 0, err
	}
	sizes := append([]int{count}, held.shape[1:]...)
	expected := data.RaggedType{Element: held.element, Sizes: sizes}
	given := rows.Type()
	if given.Element != held.element || !sameSizes(given.Sizes, sizes) {
		return 0, fmt.Errorf("The rows of `%s` from row %d are %s; SetRows was given %s.", p.Name, first, expected, given)
	}
	offset, size, rebased := data.RaggedRowsRegion(held.shape, held.offsets, first, count)
	if path, givenLength, heldLength, differ := data.RaggedLengthMismatch(sizes, rebased, rows.OffsetLists()); differ {
		positions := make([]string, len(path))
		for i, at := range path {
			positions[i] = fmt.Sprint(at)
		}
		return 0, fmt.Errorf("Item [%s] has %d entries where the offsets of `%s` give %d; SetRows keeps the row lengths.",
			strings.Join(positions, ","), givenLength, p.Name, heldLength)
	}
	// The region written is the run of the held offsets and nothing past it.
	values := rows.ValuesTensor()
	if !sameSizes(values.Type().Sizes, size) {
		return 0, fmt.Errorf("The rows of `%s` from row %d take the values %v; SetRows was given %s.", p.Name, first, size, values)
	}
	return r.setRegion(ctx, p.Name, offset, values, &age)
}

func sameSizes(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
