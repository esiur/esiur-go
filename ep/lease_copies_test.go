package ep

import (
	"context"
	"reflect"
	"sync/atomic"
	"testing"

	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/resource"
)

// A lease is a snapshot (docs/tensor-arguments.md, "LeaseCopies"): a result lease is copied when
// it is registered unless the setting is LeaseCopiesNone, and an argument lease is served by
// reference unless it is LeaseCopiesAll.

// Shelf hosts a tensor property and a function that returns the property's own tensor.
type Shelf struct {
	resource.Base
	Weights resource.Property[*data.Tensor[float32]] `esiur:"weights,regionwritable"`
}

func (*Shelf) FunctionNames() map[string]string { return map[string]string{"Share": "share"} }

// Share returns the tensor the property holds, not a copy of it.
func (s *Shelf) Share() *data.Tensor[float32] { return s.Weights.Get() }

// shareShelf hosts a Shelf whose weights count from 0 over 8 rows of 4, and gives a client the
// handle of the lease of Share's result: nothing of it is loaded yet.
func shareShelf(t *testing.T, copies LeaseCopies) (*Shelf, *TensorLease[float32]) {
	t.Helper()
	node := host(t, ServerConfig{InlineTensorLimit: 1, LeaseConfig: LeaseConfig{LeaseCopies: copies}})
	shelf := &Shelf{}
	shelf.Weights.Init(counting(8, 4))
	must(t, node.warehouse.Put(context.Background(), "sys/shelf", shelf))
	client, err := Connect(timeout(t), node.tcp, Config{})
	must(t, err)
	t.Cleanup(client.Close)
	remote, err := client.Get(timeout(t), "sys/shelf")
	must(t, err)
	v, err := remote.InvokeLeased(timeout(t), "share")
	must(t, err)
	handle, ok := v.(*TensorLease[float32])
	if !ok || handle.Head().String() != "Tensor<Float32>[8,4]" {
		t.Fatalf("share answered %#v", v)
	}
	t.Cleanup(handle.Release)
	return shelf, handle
}

// writeRows is a region write of the node into the property's tensor, in place.
func writeRows(t *testing.T, shelf *Shelf, row, count int, value float32) {
	t.Helper()
	elements := make([]float32, count*4)
	for i := range elements {
		elements[i] = value
	}
	_, err := shelf.Instance().WriteRegion(context.Background(), 0, []int{row, 0}, data.MustTensor([]int{count, 4}, elements), nil)
	must(t, err)
}

func TestAResultLeaseOfAPropertysOwnTensorReadsTheBytesItWasLeasedWith(t *testing.T) {
	shelf, handle := shareShelf(t, LeaseCopiesResults)
	ctx := timeout(t)
	old := counting(8, 4).Data

	// The caller loads the first rows, the property is written, and the caller loads the rest.
	first, err := handle.Region(ctx, []int{0, 0}, []int{4, 4})
	must(t, err)
	writeRows(t, shelf, 0, 8, -1)
	if shelf.Weights.Get().Data[0] != -1 || shelf.Weights.Get().Data[31] != -1 {
		t.Fatal("the region write did not change the property's tensor in place")
	}
	rest, err := handle.Region(ctx, []int{4, 0}, []int{4, 4})
	must(t, err)
	if !reflect.DeepEqual(first.Data, old[:16]) || !reflect.DeepEqual(rest.Data, old[16:]) {
		t.Fatalf("the lease read %v and then %v", first.Data, rest.Data)
	}
	// A whole load, and a read of rows read before, still give the old bytes.
	whole, err := handle.Load(ctx, nil)
	must(t, err)
	if !reflect.DeepEqual(whole.Data, old) {
		t.Fatalf("the lease loads %v", whole.Data)
	}
	// The property itself has the new bytes, and a new call leases those.
	if shelf.Share().Data[5] != -1 {
		t.Fatal("the property lost its write")
	}
}

func TestAResultLeaseIsServedByReferenceWithLeaseCopiesNone(t *testing.T) {
	shelf, handle := shareShelf(t, LeaseCopiesNone)
	ctx := timeout(t)
	first, err := handle.Region(ctx, []int{0, 0}, []int{4, 4})
	must(t, err)
	writeRows(t, shelf, 0, 8, -1)
	rest, err := handle.Region(ctx, []int{4, 0}, []int{4, 4})
	must(t, err)
	// Torn: the rows read before the write are the old ones, the rows read after it the new.
	if !reflect.DeepEqual(first.Data, counting(8, 4).Data[:16]) || rest.Data[0] != -1 || rest.Data[15] != -1 {
		t.Fatalf("the lease read %v and then %v", first.Data, rest.Data)
	}
}

func TestLeaseCopiesSaysWhichLeasesAreCopied(t *testing.T) {
	if (LeaseConfig{}).LeaseCopies != LeaseCopiesResults || DefaultLeaseSettings().LeaseCopies != LeaseCopiesResults {
		t.Fatal("the zero value of LeaseCopies is not Results")
	}
	for setting, name := range map[LeaseCopies]string{LeaseCopiesResults: "Results", LeaseCopiesNone: "None", LeaseCopiesAll: "All", 9: "LeaseCopies(9)"} {
		if setting.String() != name {
			t.Fatalf("%d is named %s", setting, setting)
		}
	}
	pair := startLeasePair(t, ServerConfig{}, Config{})
	if pair.server.LeaseSettings().LeaseCopies != LeaseCopiesResults {
		t.Fatal("a connection does not copy result leases by default")
	}
	// copies is the number of copies made of a tensor when it is leased, as a result or as an
	// argument of a call; byReference whether the lease then serves the tensor itself.
	copies := func(call any) (int32, bool) {
		t.Helper()
		clones := &atomic.Int32{}
		tensor := cloneCounting{counting(2, 3), clones}
		ids, err := pair.server.leases.registerOwnedLeases([]any{tensor}, call)
		must(t, err)
		tensor.Data[0] = -1
		region, err := readRaw(timeout(t), pair.client, ids[0], []int{0, 0}, []int{1, 1})
		must(t, err)
		pair.server.leases.endOwnedLeases(ids, false, nil)
		return clones.Load(), floats(t, region)[0] == -1
	}
	call := "call"
	for _, c := range []struct {
		setting              LeaseCopies
		result, argument     int32
		resultRef, argument2 bool
	}{{LeaseCopiesResults, 1, 0, false, true}, {LeaseCopiesNone, 0, 0, true, true}, {LeaseCopiesAll, 1, 1, false, false}} {
		settings := pair.server.LeaseSettings()
		settings.LeaseCopies = c.setting
		pair.server.SetLeaseSettings(settings)
		if n, byReference := copies(nil); n != c.result || byReference != c.resultRef {
			t.Fatalf("%s: a result lease was copied %d times, by reference %v", c.setting, n, byReference)
		}
		if n, byReference := copies(call); n != c.argument || byReference != c.argument2 {
			t.Fatalf("%s: an argument lease was copied %d times, by reference %v", c.setting, n, byReference)
		}
	}
	// A setting that is none of the three is the default.
	settings := pair.server.LeaseSettings()
	settings.LeaseCopies = 9
	pair.server.SetLeaseSettings(settings)
	if pair.server.LeaseSettings().LeaseCopies != LeaseCopiesResults {
		t.Fatal("an unknown setting was kept")
	}
}
