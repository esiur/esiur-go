package ep

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

// Ragged tensors between Go peers (docs/tensor-ragged.md): a ragged property, its heads, region
// updates, rows, and ragged values as arguments, results and leases.

// Corpus has a ragged property of tokens, a tensor property to compare with, and functions over
// ragged values.
type Corpus struct {
	resource.Base
	Tokens resource.Property[*data.RaggedTensor[int32]] `esiur:"tokens,regionwritable" tensor:"[*,~]"`
	Plain  resource.Property[*data.Tensor[int32]]       `tensor:"[4]"`
}

// corpusRows are rows of the given lengths whose tokens count up from start.
func corpusRows(start int32, lengths ...int) *data.RaggedTensor[int32] {
	rows := make([][]int32, len(lengths))
	next := start
	for i, n := range lengths {
		rows[i] = make([]int32, n)
		for j := range rows[i] {
			rows[i][j] = next
			next++
		}
	}
	return data.RaggedFromRows(rows...)
}

func newCorpus(lengths ...int) *Corpus {
	c := &Corpus{}
	c.Tokens.Init(corpusRows(0, lengths...))
	c.Plain.Init(data.MustTensor([]int{4}, []int32{1, 2, 3, 4}))
	return c
}

// Echo returns the ragged value it was given.
func (c *Corpus) Echo(x *data.RaggedTensor[int32]) *data.RaggedTensor[int32] { return x }

// Count reads the rows of a leased ragged value through its handle.
func (c *Corpus) Count(ctx context.Context, x *RaggedLease[int32]) (int32, error) {
	value, err := x.Load(ctx, nil)
	if err != nil {
		return 0, err
	}
	return int32(value.RowCount()), nil
}

// Keep returns the handle it was given: a return to owner.
func (c *Corpus) Keep(x *RaggedLease[int32]) *RaggedLease[int32] { return x }

// FillTokens writes value, 2 * value, ... into entries first to first+count of tokens, and
// publishes that region of the values tensor.
func (c *Corpus) FillTokens(first, count, value int32) error {
	return c.Instance().UpdateRegion("tokens", []int{int(first)}, []int{int(count)}, func() {
		elements := c.Tokens.Get().Values.Data
		for i := int32(0); i < count; i++ {
			elements[first+i] = value * (i + 1)
		}
	})
}

func hostCorpus(t *testing.T, cfg ServerConfig, lengths ...int) (*hostedNode, *Corpus) {
	t.Helper()
	node := host(t, cfg)
	corpus := newCorpus(lengths...)
	must(t, node.warehouse.Put(context.Background(), "sys/corpus", corpus))
	return node, corpus
}

func attachCorpus(t *testing.T, node *hostedNode, cfg Config) (*Connection, *RemoteResource) {
	t.Helper()
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, cfg)
	must(t, err)
	t.Cleanup(c.Close)
	remote, err := c.Get(ctx, "sys/corpus")
	must(t, err)
	return c, remote
}

func raggedRows(t *testing.T, value any) [][]int32 {
	t.Helper()
	r, ok := value.(*data.RaggedTensor[int32])
	if !ok || r == nil {
		t.Fatalf("%#v is not a ragged value of Int32", value)
	}
	if len(r.Shape) != 2 {
		t.Fatalf("%s is not [*,~]", r)
	}
	rows := make([][]int32, r.RowCount())
	list := r.Offsets[0]
	for i := range rows {
		rows[i] = append([]int32{}, r.Values.Data[list[i]:list[i+1]]...)
	}
	return rows
}

func errorIs(t *testing.T, err error, message string) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), message) {
		t.Fatalf("failed with %v, want %q", err, message)
	}
}

func TestARaggedPropertyBetweenGoPeers(t *testing.T) {
	node, corpus := hostCorpus(t, ServerConfig{}, 3, 1)
	_, remote := attachCorpus(t, node, Config{})
	ctx := timeout(t)

	p, _ := remote.TypeDef().FindProperty("tokens")
	if p.ValueType.String() != "Ragged<Int32>[*,~]" {
		t.Fatalf("tokens is declared %s", p.ValueType)
	}
	if got := raggedRows(t, remote.Value("tokens")); !reflect.DeepEqual(got, [][]int32{{0, 1, 2}, {3}}) {
		t.Fatalf("tokens %v", got)
	}

	// A region is a region of the values tensor, and the proxy's copy stays ragged.
	must(t, corpus.Instance().UpdateRegion("tokens", []int{1}, []int{2}, func() {
		corpus.Tokens.Get().Values.Data[1], corpus.Tokens.Get().Values.Data[2] = 10, 20
	}))
	eventually(t, func() bool {
		rows, ok := remote.Value("tokens").(*data.RaggedTensor[int32])
		return ok && rows.Values.Data[1] == 10 && rows.Values.Data[2] == 20
	})
	// A region that leaves the values tensor is named with it.
	errorIs(t, corpus.Instance().ModifiedRegion("tokens", []int{3}, []int{2}),
		"Property `tokens` is Ragged<Int32>[2,~] with values Tensor<Int32>[4] and has no region of size [2] at offset [3].")

	// A whole value changes the offsets.
	corpus.Tokens.Set(corpusRows(100, 1, 0, 2))
	eventually(t, func() bool {
		rows, ok := remote.Value("tokens").(*data.RaggedTensor[int32])
		return ok && rows.RowCount() == 3
	})

	// Rows of a loaded copy are read from it.
	rows, err := remote.GetRows(ctx, "tokens", 1, 2)
	must(t, err)
	if got := raggedRows(t, rows); !reflect.DeepEqual(got, [][]int32{{}, {101, 102}}) {
		t.Fatalf("rows %v", got)
	}
	_, err = remote.GetRows(ctx, "tokens", 1, 3)
	errorIs(t, err, "Property `tokens` has 3 rows; GetRows cannot read 3 rows from row 1.")
	_, err = remote.GetRows(ctx, "plain", 0, 1)
	errorIs(t, err, "Property `plain` is Tensor<Int32>[4] and has no rows.")

	// SetRows keeps the row lengths.
	revision, err := remote.SetRows(ctx, "tokens", 2, corpusRows(7, 2))
	must(t, err)
	if got := raggedRows(t, corpus.Tokens.Get()); !reflect.DeepEqual(got, [][]int32{{100}, {}, {7, 8}}) {
		t.Fatalf("the node has %v", got)
	}
	eventually(t, func() bool { return remote.Age("tokens") >= revision })
	_, err = remote.SetRows(ctx, "tokens", 0, corpusRows(0, 1, 3))
	errorIs(t, err, "Item [1] has 3 entries where the offsets of `tokens` give 0; SetRows keeps the row lengths.")
	_, err = remote.SetRows(ctx, "tokens", 2, corpusRows(0, 2, 2))
	errorIs(t, err, "Property `tokens` has 3 rows; SetRows cannot write 2 rows from row 2.")

	// A peer writes the whole value.
	must(t, remote.Set(ctx, "tokens", corpusRows(50, 2, 2)))
	if got := raggedRows(t, corpus.Tokens.Get()); !reflect.DeepEqual(got, [][]int32{{50, 51}, {52, 53}}) {
		t.Fatalf("the node has %v", got)
	}
}

func TestARaggedPropertyTooLargeForThePeerTravelsAsAHead(t *testing.T) {
	// 100 rows of 50 tokens: 20000 bytes of values, above the client's allocation limit.
	lengths := make([]int, 100)
	for i := range lengths {
		lengths[i] = 50
	}
	node, corpus := hostCorpus(t, ServerConfig{}, lengths...)
	_, remote := attachCorpus(t, node, smallClient(0))
	ctx := timeout(t)

	head := remote.TensorHead("tokens")
	if head == nil || head.Ragged == nil || remote.Value("tokens") != nil {
		t.Fatalf("tokens arrived as %v, head %v", remote.Value("tokens"), head)
	}
	if head.DescribeWithValues() != "Ragged<Int32>[100,~] with values Tensor<Int32>[5000]" {
		t.Fatalf("head %s", head.DescribeWithValues())
	}

	// Rows are read as one run of the values tensor.
	rows, err := remote.GetRows(ctx, "tokens", 3, 2)
	must(t, err)
	want := [][]int32{make([]int32, 50), make([]int32, 50)}
	for i := range want {
		for j := range want[i] {
			want[i][j] = int32((3+i)*50 + j)
		}
	}
	if got := raggedRows(t, rows); !reflect.DeepEqual(got, want) {
		t.Fatalf("rows %v", got)
	}
	empty, err := remote.GetRows(ctx, "tokens", 100, 0)
	must(t, err)
	if empty.RowCount() != 0 {
		t.Fatalf("no rows read as %s", empty)
	}

	// A region of the values tensor, and the region messages name the values tensor.
	region, err := remote.GetRegion(ctx, "tokens", []int{50}, []int{2})
	must(t, err)
	if got := floatsOfInt32(t, region); !reflect.DeepEqual(got, []int32{50, 51}) {
		t.Fatalf("region %v", got)
	}
	_, err = remote.GetRegion(ctx, "tokens", []int{4999}, []int{2})
	errorIs(t, err, "Property `tokens` is Ragged<Int32>[100,~] with values Tensor<Int32>[5000] and has no region of size [2] at offset [4999].")

	// SetRows writes with the age held as Base.
	_, err = remote.SetRows(ctx, "tokens", 1, corpusRows(-50, 50))
	must(t, err)
	if got := corpus.Tokens.Get().Values.Data[50:52]; !reflect.DeepEqual(got, []int32{-50, -49}) {
		t.Fatalf("the node has %v", got)
	}

	// A new head changes the offsets; the rows follow it.
	corpus.Tokens.Set(corpusRows(1000, append([]int{10}, lengths...)...))
	eventually(t, func() bool {
		h := remote.TensorHead("tokens")
		return h != nil && h.Ragged != nil && h.Shape[0] == 5010
	})
	rows, err = remote.GetRows(ctx, "tokens", 0, 1)
	must(t, err)
	if got := raggedRows(t, rows); len(got) != 1 || len(got[0]) != 10 || got[0][0] != 1000 {
		t.Fatalf("rows %v", got)
	}

	// Loading gives the ragged value.
	value, err := remote.LoadValue(ctx, "tokens", nil)
	must(t, err)
	loaded := raggedRows(t, value)
	if len(loaded) != 101 || loaded[100][49] != 1000+5009 {
		t.Fatalf("loaded %d rows", len(loaded))
	}
	if remote.TensorState("tokens") != TensorLoaded || remote.Value("tokens") != value {
		t.Fatal("the property did not become the loaded value")
	}
}

func floatsOfInt32(t *testing.T, value any) []int32 {
	t.Helper()
	values, ok := data.TensorData[int32](value)
	if !ok {
		t.Fatalf("%#v is not a tensor of int32", value)
	}
	return values
}

func TestRaggedOffsetsThatPassThePeerFailTheAttach(t *testing.T) {
	// 5000 rows: 20004 bytes of offsets, above the client's allocation limit whatever is a head.
	lengths := make([]int, 5000)
	for i := range lengths {
		lengths[i] = 1
	}
	node, _ := hostCorpus(t, ServerConfig{}, lengths...)
	c, err := Connect(timeout(t), node.tcp, smallClient(0))
	must(t, err)
	t.Cleanup(c.Close)
	_, err = c.Get(timeout(t), "sys/corpus")
	var refused *core.Error
	if !errors.As(err, &refused) || refused.Code != core.ParserLimitExceeded {
		t.Fatalf("the attach failed with %v", err)
	}
}

func TestRaggedValuesAsArgumentsResultsAndLeases(t *testing.T) {
	node, _ := hostCorpus(t, ServerConfig{}, 1)
	c, remote := attachCorpus(t, node, Config{})
	ctx := timeout(t)
	x := corpusRows(5, 2, 0, 3)

	// Inline both ways.
	echoed, err := remote.Invoke(ctx, "echo", x)
	must(t, err)
	if got := raggedRows(t, echoed); !reflect.DeepEqual(got, [][]int32{{5, 6}, {}, {7, 8, 9}}) {
		t.Fatalf("echo %v", got)
	}

	// Leased: the argument is read through its handle, offsets inline with the head.
	c.SetInlineTensorLimit(1)
	count, err := remote.Invoke(ctx, "count", x)
	must(t, err)
	if !numberIs(count, 3) {
		t.Fatalf("count %v", count)
	}
	echoed, err = remote.Invoke(ctx, "echo", x)
	must(t, err)
	if got := raggedRows(t, echoed); !reflect.DeepEqual(got, [][]int32{{5, 6}, {}, {7, 8, 9}}) {
		t.Fatalf("leased echo %v", got)
	}

	// A return to owner gives back the caller's own ragged value.
	kept, err := remote.Invoke(ctx, "keep", x)
	must(t, err)
	if kept != any(x) {
		t.Fatalf("keep answered %v; want the caller's own ragged value", kept)
	}
	eventually(t, func() bool { return c.leases.ownedCount() == 0 && c.leases.heldCount() == 0 })
}

func TestARaggedLeaseHandle(t *testing.T) {
	node, _ := hostCorpus(t, ServerConfig{InlineTensorLimit: 1}, 1)
	c, remote := attachCorpus(t, node, Config{})
	ctx := timeout(t)
	x := corpusRows(5, 2, 0, 3)

	// The result of echo, leased by the node, as a handle.
	result, err := remote.InvokeLeased(ctx, "echo", x)
	must(t, err)
	handle, ok := result.(*RaggedLease[int32])
	if !ok {
		t.Fatalf("echo gave %T", result)
	}
	if handle.Head().Ragged == nil || handle.String() != fmt.Sprintf("Lease %d: Ragged<Int32>[3,~]", handle.LeaseID()) {
		t.Fatalf("the handle is %s", handle)
	}
	region, err := handle.Region(ctx, []int{1}, []int{3})
	must(t, err)
	if !reflect.DeepEqual(region.Data, []int32{6, 7, 8}) {
		t.Fatalf("region %v", region.Data)
	}
	value, err := handle.Load(ctx, nil)
	must(t, err)
	if got := raggedRows(t, value); !reflect.DeepEqual(got, [][]int32{{5, 6}, {}, {7, 8, 9}}) {
		t.Fatalf("loaded %v", got)
	}
	handle.Release()
	eventually(t, func() bool { return c.leases.heldCount() == 0 })
}

// ---- SetRows checks the rows it is given -------------------------------------------------------

func TestSetRowsRefusesRowsThatAreNotARaggedValue(t *testing.T) {
	node, corpus := hostCorpus(t, ServerConfig{}, 2, 3)
	_, remote := attachCorpus(t, node, Config{})
	ctx := timeout(t)
	before := raggedRows(t, corpus.Tokens.Get())

	// One row of 2 entries by its offsets, over 5 elements: the region would reach into row 1.
	overlong := &data.RaggedTensor[int32]{
		Shape: []int{1, data.RaggedDim}, Offsets: [][]uint32{{0, 2}},
		Values: data.MustTensor([]int{5}, []int32{9, 9, 9, 9, 9}),
	}
	_, err := remote.SetRows(ctx, "tokens", 0, overlong)
	errorIs(t, err, "Ragged<Int32>[1,~] with these offsets has the values Tensor<Int32>[2]; received Tensor<Int32>[5].")

	// No offsets, and too few: refused, not a panic.
	_, err = remote.SetRows(ctx, "tokens", 0, &data.RaggedTensor[int32]{
		Shape: []int{1, data.RaggedDim}, Values: data.MustTensor([]int{2}, []int32{9, 9}),
	})
	errorIs(t, err, "Ragged<Int32>[1,~] has 1 ragged dimensions; 0 offset lists are given.")
	_, err = remote.SetRows(ctx, "tokens", 0, &data.RaggedTensor[int32]{
		Shape: []int{1, data.RaggedDim}, Offsets: [][]uint32{{0}}, Values: data.MustTensor([]int{2}, []int32{9, 9}),
	})
	errorIs(t, err, "Ragged<Int32>[1,~] needs 2 offsets for dimension 1; 1 are given.")

	if got := raggedRows(t, corpus.Tokens.Get()); !reflect.DeepEqual(got, before) {
		t.Fatalf("the node has %v; want %v", got, before)
	}
}

func TestANodeRefusesARaggedRegionValueBeforeLookingAtTheRegion(t *testing.T) {
	node, corpus := hostCorpus(t, ServerConfig{}, 2, 3)
	c, _ := attachCorpus(t, node, Config{})
	ctx := timeout(t)
	value := corpusRows(0, 1)
	want := data.RaggedRegionValueError(value).Error()
	// A resource that does not exist, and one whose property the peer may not set: the ragged
	// value is refused first either way.
	for _, id := range []uint32{0xFFFFFF, corpus.Instance().ID} {
		_, err := c.Request(ctx, packet.SetPropertyRegion, id, uint16(0), nil, []uint32{0}, value)
		var refused *core.Error
		if !errors.As(err, &refused) || refused.Type != core.Management || refused.Code != core.ParseError || refused.Message != want {
			t.Fatalf("resource %d: refused with %v; want ParseError %q", id, err, want)
		}
	}
}

// ---- GetRows reads again when the offsets move -------------------------------------------------

// largeLengths is 100 rows of 50 tokens: 20000 bytes of values, a head to smallClient.
func largeLengths(rows, length int) []int {
	lengths := make([]int, rows)
	for i := range lengths {
		lengths[i] = length
	}
	return lengths
}

// attachLargeCorpus hosts a corpus of 100 rows of 50 tokens and attaches to it as a client that
// holds it as a head.
func attachLargeCorpus(t *testing.T) (*Corpus, *RemoteResource, int) {
	t.Helper()
	node, corpus := hostCorpus(t, ServerConfig{}, largeLengths(100, 50)...)
	_, remote := attachCorpus(t, node, smallClient(0))
	if head := remote.TensorHead("tokens"); head == nil || head.Ragged == nil {
		t.Fatalf("tokens arrived as %v", remote.Value("tokens"))
	}
	p, _ := remote.TypeDef().FindProperty("tokens")
	return corpus, remote, p.Index
}

// beforeEachRead runs f before each region read GetRows sends, with the number of the read from 1.
func beforeEachRead(remote *RemoteResource, f func(read int)) {
	reads := 0
	remote.mu.Lock()
	remote.beforeRowsRead = func() { reads++; f(reads) }
	remote.mu.Unlock()
}

func TestGetRowsReadsAgainWhenTheOffsetsChangeAndGivesUpAfterThree(t *testing.T) {
	corpus, remote, index := attachLargeCorpus(t)
	ctx := timeout(t)

	// Every read is answered after a whole value with other offsets has arrived.
	reads := 0
	beforeEachRead(remote, func(read int) {
		reads = read
		if read%2 == 1 {
			corpus.Tokens.Set(corpusRows(0, largeLengths(50, 100)...))
		} else {
			corpus.Tokens.Set(corpusRows(0, largeLengths(100, 50)...))
		}
	})
	_, err := remote.GetRows(ctx, "tokens", 0, 2)
	errorIs(t, err, "The rows of `tokens` changed 3 times while they were read.")
	if reads != 3 {
		t.Fatalf("%d reads", reads)
	}

	// Once, and the second read is of the run the new offsets give.
	beforeEachRead(remote, func(read int) {
		reads = read
		if read == 1 {
			corpus.Tokens.Set(corpusRows(1000, append([]int{5, 5}, largeLengths(100, 50)...)...))
		}
	})
	eventually(t, func() bool { return remote.Age("tokens") == corpus.Instance().AgeOf(index) })
	rows, err := remote.GetRows(ctx, "tokens", 0, 2)
	must(t, err)
	if reads != 2 {
		t.Fatalf("%d reads", reads)
	}
	if got := raggedRows(t, rows); !reflect.DeepEqual(got, [][]int32{{1000, 1001, 1002, 1003, 1004}, {1005, 1006, 1007, 1008, 1009}}) {
		t.Fatalf("rows %v", got)
	}
}

func TestGetRowsReadsAgainWhenTheReadFailsAfterTheOffsetsChanged(t *testing.T) {
	corpus, remote, _ := attachLargeCorpus(t)
	ctx := timeout(t)

	// The first read is of rows 98 and 99: entries 4900 to 5000 of a values tensor that has 4500
	// by the time the node reads it, so the read fails, after the new head.
	reads := 0
	beforeEachRead(remote, func(read int) {
		reads = read
		if read == 1 {
			corpus.Tokens.Set(corpusRows(0, largeLengths(100, 45)...))
		}
	})
	rows, err := remote.GetRows(ctx, "tokens", 98, 2)
	must(t, err)
	if reads != 2 {
		t.Fatalf("%d reads", reads)
	}
	if head := remote.TensorHead("tokens"); head == nil || head.Shape[0] != 4500 {
		t.Fatalf("the head is %v", head)
	}
	got := raggedRows(t, rows)
	if len(got) != 2 || len(got[0]) != 45 || got[0][0] != 98*45 || got[1][44] != 100*45-1 {
		t.Fatalf("rows %v", got)
	}
}

func TestGetRowsTakesTheWholeStateWhenTheProxyMissedARevision(t *testing.T) {
	corpus, remote, index := attachLargeCorpus(t)
	ctx := timeout(t)

	// The proxy misses a whole value with other offsets: the counter does not move.
	dropped := 0
	remote.mu.Lock()
	remote.dropUpdate = func(i int) bool {
		if i != index || dropped > 0 {
			return false
		}
		dropped++
		return true
	}
	remote.mu.Unlock()
	corpus.Tokens.Set(corpusRows(1000, append([]int{5, 5}, largeLengths(100, 50)...)...))
	eventually(t, func() bool {
		remote.mu.Lock()
		defer remote.mu.Unlock()
		return dropped == 1
	})
	if remote.Age("tokens") == corpus.Instance().AgeOf(index) {
		t.Fatal("the proxy did not miss the value")
	}

	reads := 0
	beforeEachRead(remote, func(read int) { reads = read })
	rows, err := remote.GetRows(ctx, "tokens", 0, 2)
	must(t, err)
	if got := raggedRows(t, rows); !reflect.DeepEqual(got, [][]int32{{1000, 1001, 1002, 1003, 1004}, {1005, 1006, 1007, 1008, 1009}}) {
		t.Fatalf("rows %v", got)
	}
	if reads != 2 || remote.Age("tokens") != corpus.Instance().AgeOf(index) {
		t.Fatalf("%d reads; the proxy holds revision %d of %d", reads, remote.Age("tokens"), corpus.Instance().AgeOf(index))
	}
}

func TestGetRowsFailsWhenTheWholeStateCannotBeHad(t *testing.T) {
	corpus, remote, index := attachLargeCorpus(t)
	ctx := timeout(t)
	held := remote.Age("tokens")

	// The same values tensor in 5000 rows: 20004 bytes of offsets, above the client's limit, so
	// no value of the property is sent, and neither is the whole state.
	corpus.Tokens.Set(corpusRows(0, largeLengths(5000, 1)...))
	age := corpus.Instance().AgeOf(index)
	if age == held {
		t.Fatal("the revision did not move")
	}
	_, err := remote.GetRows(ctx, "tokens", 0, 1)
	errorIs(t, err, fmt.Sprintf("The rows of `tokens` cannot be read: the node has revision %d of the property and this proxy holds revision %d.", age, held))
}

func TestALeaseCopyHeadSharesNoOffsetsWithTheCallersValue(t *testing.T) {
	pair := startLeasePair(t, ServerConfig{LeaseConfig: LeaseConfig{LeaseCopies: LeaseCopiesAll}}, Config{})
	x := corpusRows(0, 2, 3)
	ids, err := pair.server.leases.registerOwnedLeases([]any{x}, nil)
	must(t, err)
	x.Offsets[0][1] = 4
	var offsets [][]uint32
	pair.server.leases.locked(func() { offsets = pair.server.leases.owned[ids[0]].head.Ragged.Offsets })
	if !reflect.DeepEqual(offsets, [][]uint32{{0, 2, 5}}) {
		t.Fatalf("the lease's head has the offsets %v", offsets)
	}
}
