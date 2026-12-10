package ep

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
)

// Tensors beyond one packet and region writes: a Go node and a Go client over a live
// connection, and the proxy's state machine against a scripted peer.

const (
	largeRows    = 64
	largeColumns = 256
	// 65536 bytes of weights: above the allocation limit the tests give the client.
	largeBytes            = largeRows * largeColumns * 4
	clientAllocationLimit = 16 * 1024
)

// Large is the node of esiur-dotnet's TensorLargeIntegrationTests.
type Large struct {
	resource.Base
	Weights resource.Property[*data.Tensor[float32]] `esiur:"weights,regionwritable"`
	// Writable as a whole, and not by regions.
	Plain   resource.Property[*data.Tensor[float32]]
	Counter resource.Property[int32]
	// Region writable, and holds no tensor.
	Empty resource.Property[*data.Tensor[float32]] `esiur:"empty,regionwritable"`

	mu      sync.Mutex
	refusal string
	// Refuses the regions that start with a negative element, with "Not today.".
	refuseNegative bool
	regionWrites   int
	senders        []*Connection
}

func newLarge() *Large {
	l := &Large{}
	l.Weights.Init(data.MustTensor([]int{largeRows, largeColumns}, make([]float32, largeRows*largeColumns)))
	l.Plain.Init(data.MustTensor([]int{2, 3}, make([]float32, 6)))
	l.Counter.Init(3)
	return l
}

// RegionWriting sees a region write before it is applied; an error refuses it.
func (l *Large) RegionWriting(ctx context.Context, property *resource.HostedProperty, region data.TensorRegion) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.refusal != "" {
		return errors.New(l.refusal)
	}
	if elements, ok := data.TensorData[float32](region.Value); ok && l.refuseNegative && len(elements) > 0 && elements[0] < 0 {
		return errors.New("Not today.")
	}
	l.regionWrites++
	l.senders = append(l.senders, ConnectionFrom(ctx))
	return nil
}

func (l *Large) refuse(message string) { l.mu.Lock(); l.refusal = message; l.mu.Unlock() }

// fillRows changes rows in place and publishes them, as one step with the region reads of peers.
func (l *Large) fillRows(row, count int, value float32) error {
	return l.Instance().UpdateRegion("weights", []int{row, 0}, []int{count, largeColumns}, func() {
		elements := l.Weights.Get().Data[row*largeColumns : (row+count)*largeColumns]
		for i := range elements {
			elements[i] = value
		}
	})
}

// snapshot is the node's tensor and its age at one revision.
func (l *Large) snapshot() (elements []float32, age uint64) {
	l.Instance().Synchronize(func(resource.Cursor) {
		elements = append([]float32{}, l.Weights.Get().Data...)
		age = l.Instance().AgeOf(0)
	})
	return elements, age
}

func hostLarge(t *testing.T, cfg ServerConfig) (*hostedNode, *Large) {
	t.Helper()
	node := host(t, cfg)
	large := newLarge()
	must(t, node.warehouse.Put(context.Background(), "sys/large", large))
	return node, large
}

func smallClient(maximumTensorSize int64) Config {
	parser := DefaultParserConfig()
	parser.MaximumAllocationSize = clientAllocationLimit
	return Config{Parser: &parser, MaximumTensorSize: maximumTensorSize}
}

func attachLarge(t *testing.T, node *hostedNode, cfg Config) (*Connection, *RemoteResource) {
	t.Helper()
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, cfg)
	must(t, err)
	t.Cleanup(c.Close)
	remote, err := c.Get(ctx, "sys/large")
	must(t, err)
	return c, remote
}

// copyOf reads the proxy's copy and its age while no update is applied to it.
func copyOf(t *testing.T, r *RemoteResource) (elements []float32, age uint64) {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	if tensor, ok := r.values[0].(*data.Tensor[float32]); ok && tensor != nil {
		elements = append([]float32{}, tensor.Data...)
	}
	return elements, r.ages[0]
}

// inStep waits until the proxy's copy is at the node's revision, and compares the elements.
func inStep(t *testing.T, r *RemoteResource, l *Large) {
	t.Helper()
	var got, want []float32
	deadline := time.Now().Add(10 * time.Second)
	for {
		var age, nodeAge uint64
		want, nodeAge = l.snapshot()
		got, age = copyOf(t, r)
		if age == nodeAge && r.TensorState("weights") == TensorLoaded {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the copy is at revision %d (%s) and the node at %d", age, r.TensorState("weights"), nodeAge)
		}
		time.Sleep(2 * time.Millisecond)
	}
	if len(got) != len(want) {
		t.Fatalf("the copy has %d elements, the node %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d (row %d) is %v on the proxy and %v on the node", i, i/largeColumns, got[i], want[i])
		}
	}
}

func messageOf(t *testing.T, err error) (core.ExceptionCode, string) {
	t.Helper()
	var e *core.Error
	if !errors.As(err, &e) {
		t.Fatalf("%v (%T) is not an Esiur error", err, err)
	}
	return e.Code, e.Message
}

func TestRevisionConflictHasTheCodeOfEsiurDotnet(t *testing.T) {
	if core.CursorExpired != 46 || core.RevisionConflict != 47 || core.RevisionConflict.String() != "RevisionConflict" {
		t.Fatalf("CursorExpired is %d and RevisionConflict %d (%s)", core.CursorExpired, core.RevisionConflict, core.RevisionConflict)
	}
	if packet.SetPropertyRegion != 0x05 || packet.GetPropertyRegion != 0x06 {
		t.Fatal("the region requests have other codes")
	}
}

// The arguments this library composes for the two requests are the bytes esiur-dotnet composes.
func TestRegionRequestArgumentsMatchTheDotnetVectors(t *testing.T) {
	row := data.MustTensor([]int{1, 3}, []float32{7, 8, 9})
	base := uint64(9)
	vectors := []struct {
		name string
		args []any
		want string
	}{
		{"GetPropertyRegion", regionReadArguments(7, 2, []int{1, 0}, []int{1, 3}), "4a0e08070802880448080100c8020103"},
		{"SetPropertyRegion", regionWriteArguments(7, 2, nil, []int{1, 0}, row),
			"4a2408070802008804480801008817490a0201000000030000000000e0400000004100001041"},
		{"SetPropertyRegion with a base", regionWriteArguments(7, 2, &base, []int{1, 0}, row),
			"4a250807080208098804480801008817490a0201000000030000000000e0400000004100001041"},
	}
	c := NewConnection(Config{})
	for _, v := range vectors {
		tdu, err := c.composeArgs(v.args)
		must(t, err)
		if got := hex.EncodeToString(tdu); got != v.want {
			t.Errorf("%s composes to\n  %s, esiur-dotnet composes\n  %s", v.name, got, v.want)
		}
	}
	// And the node reads them, type continuation included.
	raw, _ := hex.DecodeString(vectors[0].want)
	args, err := c.Parser().Parse(raw)
	must(t, err)
	list := args.([]any)
	if got := fmt.Sprint(readRegionExtents(list[2]), readRegionExtents(list[3])); got != "[1 0] [1 3]" {
		t.Fatalf("the offset and the size read as %s", got)
	}
	if got := fmt.Sprint(readRegionExtents("x"), readRegionExtents([]any{"x", int64(2)}), readRegionExtents(nil), readRegionExtents([]uint64{1 << 40})); got != "[-1] [-1 2] [-1] [-1]" {
		t.Fatalf("extents that are none read as %s", got)
	}
	if readRegionBase(uint8(9)) != 9 || readRegionBase("x") != 1<<64-1 || readRegionBase(uint64(1<<63)) != 1<<63 {
		t.Fatal("a base is read wrong")
	}
}

func TestATensorAboveThePeersLimitAttachesAsAHeadAndTheRestIsThere(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	must(t, large.fillRows(3, 1, 6))
	_, remote := attachLarge(t, node, smallClient(0))

	head := remote.TensorHead("weights")
	if head == nil || head.String() != "Tensor<Float32>[64,256]" || head.ByteLength() != largeBytes {
		t.Fatalf("the head is %v", head)
	}
	if remote.Value("weights") != nil || remote.TensorState("weights") != TensorUnloaded {
		t.Fatalf("an unloaded tensor reads as %v and is %s", remote.Value("weights"), remote.TensorState("weights"))
	}
	if remote.Age("weights") != large.Instance().AgeOf(0) {
		t.Fatalf("the head is at revision %d, the node at %d", remote.Age("weights"), large.Instance().AgeOf(0))
	}
	// The other properties are there, and a tensor within the limits is inline.
	if remote.Value("counter") != int32(3) && fmt.Sprint(remote.Value("counter")) != "3" {
		t.Fatalf("counter %#v", remote.Value("counter"))
	}
	if got := data.AsTensor(remote.Value("plain")); got == nil || got.String() != "Tensor<Float32>[2,3]" ||
		remote.TensorHead("plain") != nil || remote.TensorState("plain") != TensorLoaded {
		t.Fatalf("plain %v", remote.Value("plain"))
	}
	if remote.TensorHead("counter") != nil || remote.TensorHead("nothing") != nil {
		t.Fatal("a property that holds no tensor has a head")
	}
}

func TestARegionOfAnUnloadedTensorIsReadWithoutTheRest(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	must(t, large.fillRows(10, 2, 4))
	c, remote := attachLarge(t, node, smallClient(0))
	ctx := timeout(t)

	rows, err := remote.GetRegion(ctx, "weights", []int{9, 0}, []int{3, 2})
	must(t, err)
	if got := floats(t, rows); !reflect.DeepEqual(got, []float32{0, 0, 4, 4, 4, 4}) || rows.String() != "Tensor<Float32>[3,2]" {
		t.Fatalf("the region is %s %v", rows, got)
	}
	// Reading a part loads nothing.
	if remote.Value("weights") != nil || remote.TensorState("weights") != TensorUnloaded {
		t.Fatal("a region read loaded the tensor")
	}

	// The two refusals, checked against the head before anything is sent, with the node's
	// messages.
	_, err = remote.GetRegion(ctx, "weights", []int{0, 0}, []int{1, 300})
	if err == nil || err.Error() != "Property `weights` is Tensor<Float32>[64,256] and has no region of size [1,300] at offset [0,0]." {
		t.Fatalf("a region the tensor does not have: %v", err)
	}
	_, err = remote.GetRegion(ctx, "counter", []int{0}, []int{1})
	if err == nil || err.Error() != "Property `counter` holds no tensor to take a region of." {
		t.Fatalf("a region of no tensor: %v", err)
	}

	// And the node's own, for a request that reaches it.
	ask := func(id uint32, index int, offset, size []int) error {
		done := make(chan error, 1)
		must(t, c.getPropertyRegion(id, index, offset, size, func(_ uint64, _ data.AnyTensor, err error) { done <- err }))
		select {
		case err := <-done:
			return err
		case <-ctx.Done():
			t.Fatal("no answer to a region read")
			return nil
		}
	}
	id := remote.InstanceID()
	code, message := messageOf(t, ask(id, 0, []int{1, 0}, []int{1, 300}))
	if code != core.RuntimeException || message != "Property `weights` is Tensor<Float32>[64,256] and has no region of size [1,300] at offset [1,0]." {
		t.Fatalf("the node refuses a region it does not have with %s %q", code, message)
	}
	code, message = messageOf(t, ask(id, 2, []int{0}, []int{1}))
	if code != core.RuntimeException || message != "Property `counter` holds no tensor to take a region of." {
		t.Fatalf("the node refuses a region of no tensor with %s %q", code, message)
	}
	if code, _ = messageOf(t, ask(id, 99, []int{0}, []int{1})); code != core.PropertyNotFound {
		t.Fatalf("a property that is not there: %s", code)
	}
	if code, _ = messageOf(t, ask(1<<30, 0, []int{0}, []int{1})); code != core.ResourceNotFound {
		t.Fatalf("a resource that is not there: %s", code)
	}
	// The ordering a load relies on exists only for an attached resource.
	other, err := c.ResourceID(ctx, "sys/greeter")
	must(t, err)
	if code, _ = messageOf(t, ask(other, 0, []int{0}, []int{1})); code != core.NotAttached {
		t.Fatalf("a resource that is not attached: %s", code)
	}
}

func TestARegionTooLargeForTheReplyIsRefusedAndASmallerOneIsNot(t *testing.T) {
	node, _ := hostLarge(t, ServerConfig{})
	_, remote := attachLarge(t, node, smallClient(0))
	ctx := timeout(t)

	// 32 rows are 32 KiB, twice what the client accepts in one value.
	_, err := remote.GetRegion(ctx, "weights", []int{0, 0}, []int{32, largeColumns})
	code, message := messageOf(t, err)
	if code != core.ParserLimitExceeded || !strings.Contains(message, "exceeding its advertised 16384-byte limit") {
		t.Fatalf("a region above the limit: %s %q", code, message)
	}
	rows, err := remote.GetRegion(ctx, "weights", []int{0, 0}, []int{16, largeColumns})
	must(t, err)
	if rows.Len() != 16*largeColumns {
		t.Fatalf("a region at the limit has %d elements", rows.Len())
	}
}

func TestLoadTensorFetchesTheChunksAndKeepsTheCopyLive(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	_, remote := attachLarge(t, node, smallClient(0))
	ctx := timeout(t)
	must(t, large.fillRows(0, 64, 1))
	must(t, large.fillRows(10, 3, 2))
	// The two regions have arrived: one as a head, since 64 KiB do not fit, and one with its
	// elements, which an unloaded property drops.
	eventually(t, func() bool { return remote.Age("weights") == large.Instance().AgeOf(0) })

	var mu sync.Mutex
	var last, total int64
	calls := 0
	loaded, err := remote.LoadTensor(ctx, "weights", func(done, all int64) {
		mu.Lock()
		last, total = done, all
		calls++
		mu.Unlock()
	})
	must(t, err)
	inStep(t, remote, large)
	if remote.Value("weights") != any(loaded) || remote.TensorHead("weights") != nil {
		t.Fatal("the tensor loaded is not the one the property holds")
	}
	// 64 KiB in chunks of 16 KiB: the client's allocation limit bounds the chunk.
	time.Sleep(50 * time.Millisecond)
	mu.Lock()
	if calls != 4 || total != largeBytes || last != total {
		t.Fatalf("progress was told %d times and ended at %d of %d", calls, last, total)
	}
	mu.Unlock()

	// From here a region is applied to the copy like to any loaded tensor.
	buffer := loaded.(*data.Tensor[float32]).Data
	must(t, large.fillRows(20, 1, 9))
	inStep(t, remote, large)
	current := remote.Value("weights").(*data.Tensor[float32])
	if &current.Data[0] != &buffer[0] {
		t.Fatal("a region after the load was written into another buffer")
	}

	// A loaded property answers a region from the copy.
	row, err := remote.GetRegion(ctx, "weights", []int{20, 0}, []int{1, 2})
	must(t, err)
	if got := floats(t, row); !reflect.DeepEqual(got, []float32{9, 9}) {
		t.Fatalf("a region of the copy is %v", got)
	}
	// Loading what is loaded gives the tensor held.
	again, err := remote.LoadTensor(ctx, "weights", nil)
	must(t, err)
	if again != remote.Value("weights") {
		t.Fatal("a second load gave another tensor")
	}
	if _, err := remote.LoadTensor(ctx, "counter", nil); err == nil || err.Error() != "Property `counter` holds no tensor to load." {
		t.Fatalf("loading what is no tensor: %v", err)
	}
}

// A load while the node writes regions at random ends with a copy equal to the node's tensor.
// The writer stops after maximumWrites: unpaced on one CPU it would otherwise starve the load and
// leave the copy more region notifications behind than it can take before inStep gives up.
func TestALoadWhileTheNodeWritesEndsWithTheNodesTensor(t *testing.T) {
	const maximumWrites = 20000
	for seed := int64(1); seed <= 8; seed++ {
		t.Run(fmt.Sprintf("seed %d", seed), func(t *testing.T) {
			node, large := hostLarge(t, ServerConfig{})
			_, remote := attachLarge(t, node, smallClient(0))
			ctx := timeout(t)

			random := rand.New(rand.NewSource(seed))
			var stop atomic.Bool
			var writes atomic.Int64
			written := make(chan struct{})
			go func() {
				defer close(written)
				value := float32(1)
				for !stop.Load() && writes.Load() < maximumWrites {
					row := random.Intn(largeRows)
					count := 1 + random.Intn(min(4, largeRows-row))
					if err := large.fillRows(row, count, value); err != nil {
						t.Error(err)
						return
					}
					value++
					writes.Add(1)
					// Paced on odd seeds; on even ones the node writes as fast as it can.
					if seed%2 == 1 {
						time.Sleep(time.Duration(random.Intn(3)) * time.Millisecond)
					}
				}
			}()
			time.Sleep(5 * time.Millisecond)
			before := writes.Load()
			loaded, err := remote.LoadTensor(ctx, "weights", nil)
			during := writes.Load() - before
			time.Sleep(10 * time.Millisecond)
			stop.Store(true)
			<-written
			must(t, err)
			if loaded == nil {
				t.Fatal("no tensor was loaded")
			}
			inStep(t, remote, large)
			t.Logf("%d region writes during the load, %d in all", during, writes.Load())
		})
	}
}

func TestATensorWithinTheBoundIsLoadedBeforeTheAttachCompletes(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	must(t, large.fillRows(3, 1, 6))
	c, remote := attachLarge(t, node, smallClient(1024*1024))
	if c.MaximumTensorSize() != 1024*1024 || c.TensorChunkSize() != DefaultTensorChunkSize || c.TensorFetchWindow() != DefaultTensorFetchWindow {
		t.Fatal("the settings are not the configured ones")
	}
	if remote.TensorHead("weights") != nil || remote.TensorState("weights") != TensorLoaded {
		t.Fatal("the tensor is not loaded when the attach completes")
	}
	inStep(t, remote, large)

	// A head above the bound stays unloaded.
	c2, err := Connect(timeout(t), node.tcp, smallClient(largeBytes-1))
	must(t, err)
	defer c2.Close()
	unloaded, err := c2.Get(timeout(t), "sys/large")
	must(t, err)
	if unloaded.TensorState("weights") != TensorUnloaded || unloaded.Value("weights") != nil {
		t.Fatal("a tensor above the bound was loaded")
	}
}

func TestANewTensorForALoadedPropertyIsLoadedAgain(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	_, remote := attachLarge(t, node, smallClient(0))
	ctx := timeout(t)
	_, err := remote.LoadTensor(ctx, "weights", nil)
	must(t, err)

	// A new tensor of another shape: a whole value, which this client receives as a head.
	replaced := data.MustTensor([]int{32, largeColumns}, make([]float32, 32*largeColumns))
	for i := range replaced.Data {
		replaced.Data[i] = 5
	}
	large.Weights.Set(replaced)
	inStep(t, remote, large)
	if got := data.AsTensor(remote.Value("weights")).String(); got != "Tensor<Float32>[32,256]" {
		t.Fatalf("the property holds %s", got)
	}
	if remote.TensorHead("weights") != nil {
		t.Fatal("the property kept a head")
	}
}

func TestARegionTooLargeToSendIsFetchedIntoTheLoadedTensor(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	_, remote := attachLarge(t, node, smallClient(0))
	ctx := timeout(t)
	loaded, err := remote.LoadTensor(ctx, "weights", nil)
	must(t, err)
	buffer := loaded.(*data.Tensor[float32]).Data

	var changes recorder
	_, err = remote.OnPropertyChange("weights", func(change PropertyChange) { changes.add(change) })
	must(t, err)

	// 32 rows are 32 KiB: more than the client accepts in one value, so the region arrives as
	// its head and the box is fetched in chunks.
	must(t, large.fillRows(8, 32, 7))
	inStep(t, remote, large)
	current := remote.Value("weights").(*data.Tensor[float32])
	if &current.Data[0] != &buffer[0] {
		t.Fatal("the box was fetched into another buffer")
	}
	eventually(t, func() bool { return len(changes.get()) >= 2 })
	first := changes.get()[0].(PropertyChange)
	if first.Region != nil || first.Head == nil || first.Head.String() != "Tensor<Float32>[32,256]" || !reflect.DeepEqual(first.RegionOffset, []int{8, 0}) {
		t.Fatalf("the region that came without elements was told as %+v", first)
	}
	last := changes.get()[len(changes.get())-1].(PropertyChange)
	if last.Value == nil || last.Head != nil || last.Region != nil {
		t.Fatalf("the end of the fetch was told as %+v", last)
	}
}

func TestUnloadTensorReturnsThePropertyToItsHead(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	_, remote := attachLarge(t, node, smallClient(0))
	ctx := timeout(t)
	_, err := remote.LoadTensor(ctx, "weights", nil)
	must(t, err)

	var seen recorder
	_, err = remote.OnProperty("weights", seen.add)
	must(t, err)
	must(t, remote.UnloadTensor("weights"))
	if remote.Value("weights") != nil || remote.TensorState("weights") != TensorUnloaded {
		t.Fatal("an unloaded tensor is still there")
	}
	if head := remote.TensorHead("weights"); head == nil || head.String() != "Tensor<Float32>[64,256]" {
		t.Fatalf("the head after unloading is %v", head)
	}
	eventually(t, func() bool { return len(seen.get()) == 1 && seen.get()[0] == nil })

	// A region update then only advances the age; the elements are dropped.
	must(t, large.fillRows(1, 1, 3))
	eventually(t, func() bool { return remote.Age("weights") == large.Instance().AgeOf(0) })
	if remote.Value("weights") != nil {
		t.Fatal("a region loaded an unloaded tensor")
	}
	// And it is not kept loaded any more: a new tensor stays a head.
	large.Weights.Set(data.MustTensor([]int{largeRows, largeColumns}, make([]float32, largeRows*largeColumns)))
	eventually(t, func() bool { return remote.Age("weights") == large.Instance().AgeOf(0) })
	if remote.Value("weights") != nil || remote.TensorState("weights") != TensorUnloaded {
		t.Fatal("a new tensor was loaded for a property that was unloaded")
	}
	// A part is still read.
	row, err := remote.GetRegion(ctx, "weights", []int{1, 0}, []int{1, 1})
	must(t, err)
	if got := floats(t, row); !reflect.DeepEqual(got, []float32{0}) {
		t.Fatalf("a region after the unload is %v", got)
	}
}

func TestTheNodesInlineLimitMakesASmallTensorAHead(t *testing.T) {
	// Above the 24 bytes of `plain`, below the weights; the client has the default limits.
	node, large := hostLarge(t, ServerConfig{InlineTensorLimit: 1024})
	_, remote := attachLarge(t, node, Config{})
	if remote.TensorState("weights") != TensorUnloaded || remote.TensorState("plain") != TensorLoaded {
		t.Fatalf("weights is %s and plain %s", remote.TensorState("weights"), remote.TensorState("plain"))
	}
	// A whole value and a region above it are heads too.
	var changes recorder
	_, err := remote.OnPropertyChange("weights", func(change PropertyChange) { changes.add(change) })
	must(t, err)
	must(t, large.fillRows(0, 2, 1)) // 2048 bytes
	must(t, large.fillRows(5, 1, 1)) // 1024 bytes: not above the limit
	eventually(t, func() bool { return len(changes.get()) == 2 })
	first, second := changes.get()[0].(PropertyChange), changes.get()[1].(PropertyChange)
	if first.Head == nil || first.Head.String() != "Tensor<Float32>[2,256]" || first.Region != nil {
		t.Fatalf("a region above the inline limit was told as %+v", first)
	}
	if second.Head != nil || second.Region == nil || second.Region.Value.String() != "Tensor<Float32>[1,256]" || second.Value != nil {
		t.Fatalf("a region within the inline limit was told as %+v", second)
	}
	loaded, err := remote.LoadTensor(timeout(t), "weights", nil)
	must(t, err)
	if loaded.Len() != largeRows*largeColumns {
		t.Fatal("the tensor was not loaded whole")
	}
	inStep(t, remote, large)
}

// The tensors of an attach reply become heads, largest first, until those left inline are at
// most half of the peer's packet limit.
func TestAttachRepliesStayWithinHalfAPacket(t *testing.T) {
	node, _ := hostLarge(t, ServerConfig{})
	parser := DefaultParserConfig()
	parser.MaximumPacketSize = 100 * 1024 // 64 KiB of weights are more than half of it
	_, remote := attachLarge(t, node, Config{Parser: &parser})
	if remote.TensorState("weights") != TensorUnloaded || remote.TensorState("plain") != TensorLoaded {
		t.Fatalf("weights is %s and plain %s", remote.TensorState("weights"), remote.TensorState("plain"))
	}
	parser.MaximumPacketSize = 200 * 1024
	_, inline := attachLarge(t, node, Config{Parser: &parser})
	if inline.TensorState("weights") != TensorLoaded || inline.Value("weights") == nil {
		t.Fatal("a tensor within half a packet is not inline")
	}
}

func TestARegionWriteChangesTheNodeAndComesBackAsANotification(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	writerConnection, writer := attachLarge(t, node, Config{})
	_, reader := attachLarge(t, node, Config{})
	ctx := timeout(t)

	row := data.MustTensor([]int{1, largeColumns}, make([]float32, largeColumns))
	for i := range row.Data {
		row.Data[i] = float32(i)
	}
	before := writer.Value("weights").(*data.Tensor[float32]).Data[5*largeColumns+7]
	revision, err := writer.SetRegion(ctx, "weights", []int{5, 0}, row)
	must(t, err)
	if before != 0 {
		t.Fatal("the proxy wrote the region into its copy before it was told")
	}
	if nodeAge := large.Instance().AgeOf(0); revision != nodeAge {
		t.Fatalf("the write was given revision %d and the node is at %d", revision, nodeAge)
	}
	// Both copies equal the node's tensor: the write reaches the writer as the notification
	// every subscriber receives.
	inStep(t, writer, large)
	inStep(t, reader, large)
	elements, _ := large.snapshot()
	if elements[5*largeColumns+7] != 7 || elements[4*largeColumns+7] != 0 {
		t.Fatal("the node did not take the row")
	}
	if writer.Age("weights") != revision {
		t.Fatalf("the writer's copy is at %d after a write at %d", writer.Age("weights"), revision)
	}
	// The resource saw the write, and who sent it.
	large.mu.Lock()
	defer large.mu.Unlock()
	if large.regionWrites != 1 || len(large.senders) != 1 || large.senders[0] == nil ||
		large.senders[0].RemoteHeaders() == nil || writerConnection == nil {
		t.Fatalf("the resource saw %d region writes", large.regionWrites)
	}
}

// An empty region is a write like any other (docs/tensor-region-writes.md, "Node";
// docs/review-follow-ups.md, item 7): Base is checked, the resource is asked, no element changes,
// the property takes the next revision and every copy is told with a PropertyRegionModified of
// no elements. A read of an empty region answers a tensor of no elements; one past the end is
// refused.
func TestAnEmptyRegionIsWrittenAndReadLikeAnyOther(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	c, writer := attachLarge(t, node, Config{})
	_, reader := attachLarge(t, node, Config{})
	ctx := timeout(t)
	id := writer.InstanceID()
	before, age := large.snapshot()

	// A conditional write on another revision loses, empty or not.
	empty := data.MustTensor([]int{0, largeColumns}, []float32{})
	_, err := writer.SetRegionAt(ctx, "weights", []int{3, 0}, empty, age+1)
	code, message := messageOf(t, err)
	if code != core.RevisionConflict || message != fmt.Sprintf("Property `weights` is at revision %d and the write builds on revision %d.", age, age+1) {
		t.Fatalf("a write on another revision: %s %q", code, message)
	}

	// With the property's revision it is taken, and takes the next revision.
	revision, err := writer.SetRegionAt(ctx, "weights", []int{3, 0}, empty, age)
	must(t, err)
	if revision <= age || large.Instance().AgeOf(0) != revision {
		t.Fatalf("the empty write was given revision %d after %d; the node is at %d", revision, age, large.Instance().AgeOf(0))
	}
	// Empty in the last dimension, and at the end of the tensor.
	for _, write := range []struct {
		offset []int
		value  *data.Tensor[float32]
	}{
		{[]int{5, 7}, data.MustTensor([]int{2, 0}, []float32{})},
		{[]int{largeRows, 0}, data.MustTensor([]int{0, largeColumns}, []float32{})},
	} {
		next, err := writer.SetRegion(ctx, "weights", write.offset, write.value)
		must(t, err)
		if next <= revision {
			t.Fatalf("the write at %v was given revision %d after %d", write.offset, next, revision)
		}
		revision = next
	}
	after, _ := large.snapshot()
	if !reflect.DeepEqual(after, before) {
		t.Fatal("an empty write changed an element")
	}
	large.mu.Lock()
	asked := large.regionWrites
	large.mu.Unlock()
	if asked != 3 {
		t.Fatalf("the resource was asked %d times", asked)
	}
	// The notifications bring both copies to the revision of the last write.
	eventually(t, func() bool { return writer.Age("weights") == revision && reader.Age("weights") == revision })
	inStep(t, writer, large)
	inStep(t, reader, large)

	// Past the end: refused, and nothing changes.
	_, err = c.SetPropertyRegion(ctx, id, 0, nil, []int{largeRows + 1, 0}, empty)
	code, message = messageOf(t, err)
	if code != core.RuntimeException || message != "Property `weights` is Tensor<Float32>[64,256] and has no region of size [0,256] at offset [65,0]." {
		t.Fatalf("an empty region past the end: %s %q", code, message)
	}
	if large.Instance().AgeOf(0) != revision {
		t.Fatal("a refused write took a revision")
	}

	// A read of an empty region, from the node.
	read := func(offset, size []int) (data.AnyTensor, uint64, error) {
		type answer struct {
			age    uint64
			region data.AnyTensor
			err    error
		}
		done := make(chan answer, 1)
		must(t, c.getPropertyRegion(id, 0, offset, size, func(age uint64, region data.AnyTensor, err error) {
			done <- answer{age, region, err}
		}))
		select {
		case a := <-done:
			return a.region, a.age, a.err
		case <-ctx.Done():
			t.Fatal("no answer to a region read")
		}
		return nil, 0, nil
	}
	region, at, err := read([]int{3, 0}, []int{0, largeColumns})
	must(t, err)
	if at != revision || !reflect.DeepEqual(region.Type().Sizes, []int{0, largeColumns}) || region.Len() != 0 {
		t.Fatalf("an empty region read as %v at %d", region, at)
	}
	_, _, err = read([]int{largeRows + 1, 0}, []int{0, largeColumns})
	if code, message := messageOf(t, err); code != core.RuntimeException ||
		message != "Property `weights` is Tensor<Float32>[64,256] and has no region of size [0,256] at offset [65,0]." {
		t.Fatalf("an empty region read past the end: %v", err)
	}
}

func TestAConditionalWriteLosesAgainstAnotherModificationAndSucceedsOnRetry(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	_, remote := attachLarge(t, node, Config{})
	ctx := timeout(t)
	row := data.MustTensor([]int{1, largeColumns}, make([]float32, largeColumns))
	for i := range row.Data {
		row.Data[i] = 3
	}

	// With the age of the copy the write is taken.
	first, err := remote.SetRegionAt(ctx, "weights", []int{1, 0}, row, remote.Age("weights"))
	must(t, err)
	eventually(t, func() bool { return remote.Age("weights") == first })

	// Somebody else changes the property between the copy and the write.
	stale := remote.Age("weights")
	must(t, large.fillRows(40, 1, 8))
	current := large.Instance().AgeOf(0)
	_, err = remote.SetRegionAt(ctx, "weights", []int{2, 0}, row, stale)
	code, message := messageOf(t, err)
	if code != core.RevisionConflict || message != fmt.Sprintf("Property `weights` is at revision %d and the write builds on revision %d.", current, stale) {
		t.Fatalf("a write that lost: %s %q", code, message)
	}
	var e *core.Error
	if errors.As(err, &e); e.Type != core.Exception {
		t.Fatalf("a conflict is an error of type %d", e.Type)
	}
	if elements, _ := large.snapshot(); elements[2*largeColumns] != 0 {
		t.Fatal("a refused write changed the node")
	}

	// The writer waits for its copy to reach the revision named, computes again and retries.
	eventually(t, func() bool { return remote.Age("weights") == current })
	second, err := remote.SetRegionAt(ctx, "weights", []int{2, 0}, row, remote.Age("weights"))
	must(t, err)
	if second <= current {
		t.Fatalf("the retry was given revision %d after %d", second, current)
	}
	inStep(t, remote, large)
}

func TestARegionWriteIsRefusedWhereThePropertyOrTheResourceSaysSo(t *testing.T) {
	node, large := hostLarge(t, ServerConfig{})
	c, remote := attachLarge(t, node, Config{})
	ctx := timeout(t)
	id := remote.InstanceID()
	row := data.MustTensor([]int{1, 3}, []float32{1, 2, 3})
	refusedWith := func(what string, err error, code core.ExceptionCode, message string) {
		t.Helper()
		gotCode, gotMessage := messageOf(t, err)
		if gotCode != code || gotMessage != message {
			t.Fatalf("%s: %s %q, want %s %q", what, gotCode, gotMessage, code, message)
		}
	}

	// A property that is writable as a whole, and not by regions.
	_, err := remote.SetRegion(ctx, "plain", []int{0, 0}, row)
	refusedWith("not region writable", err, core.RuntimeException, "Property `plain` does not accept region writes.")
	if got := floats(t, large.Plain.Get()); !reflect.DeepEqual(got, make([]float32, 6)) {
		t.Fatalf("a refused write changed the node: %v", got)
	}

	// The resource refuses: its message is what the client receives, and nothing has changed.
	wide := data.MustTensor([]int{1, largeColumns}, make([]float32, largeColumns))
	wide.Data[0] = 4
	age := large.Instance().AgeOf(0)
	large.refuse("Not today.")
	_, err = remote.SetRegion(ctx, "weights", []int{0, 0}, wide)
	refusedWith("the resource refuses", err, core.RuntimeException, "Not today.")
	if elements, now := large.snapshot(); elements[0] != 0 || now != age {
		t.Fatal("a write the resource refused changed the node")
	}
	large.refuse("")

	// What the client checks before it sends, with the node's messages.
	_, err = remote.SetRegion(ctx, "weights", []int{0, 0}, data.MustTensor([]int{1, 1}, []float64{1}))
	if err == nil || err.Error() != "Property `weights` is Tensor<Float32>[64,256] and cannot take a region of Tensor<Float64>." {
		t.Fatalf("another element type: %v", err)
	}
	_, err = remote.SetRegion(ctx, "weights", []int{63, 0}, data.MustTensor([]int{2, 1}, []float32{1, 2}))
	if err == nil || err.Error() != "Property `weights` is Tensor<Float32>[64,256] and has no region of size [2,1] at offset [63,0]." {
		t.Fatalf("a region that does not fit: %v", err)
	}
	if _, err = remote.SetRegion(ctx, "weights", []int{0, 0}, nil); err == nil {
		t.Fatal("a region that is no tensor was sent")
	}

	// And the node's own checks, for a request that reaches it.
	_, err = c.SetPropertyRegion(ctx, id, 0, nil, []int{0, 0}, data.MustTensor([]int{1, 1}, []float64{1}))
	refusedWith("another element type", err, core.RuntimeException,
		"Property `weights` is Tensor<Float32>[64,256] and cannot take a region of Tensor<Float64>.")
	_, err = c.SetPropertyRegion(ctx, id, 0, nil, []int{63, 0}, data.MustTensor([]int{2, 1}, []float32{1, 2}))
	refusedWith("a region that does not fit", err, core.RuntimeException,
		"Property `weights` is Tensor<Float32>[64,256] and has no region of size [2,1] at offset [63,0].")
	_, err = c.SetPropertyRegion(ctx, id, 3, nil, []int{0, 0}, row)
	refusedWith("no tensor", err, core.RuntimeException, "Property `empty` holds no tensor to take a region of.")
	_, err = c.Request(ctx, packet.SetPropertyRegion, id, uint16(0), nil, []uint32{0, 0}, "x")
	refusedWith("no tensor sent", err, core.RuntimeException, "Property `weights` cannot take a region that is no tensor.")
	_, err = c.SetPropertyRegion(ctx, id, 99, nil, []int{0, 0}, row)
	refusedWith("no such property", err, core.PropertyNotFound, "")
	_, err = c.SetPropertyRegion(ctx, 1<<30, 0, nil, []int{0, 0}, row)
	refusedWith("no such resource", err, core.ResourceNotFound, "")

	// A write the node's advertised limits would refuse is not sent.
	huge := data.MustTensor([]int{1, 2 * 1024 * 1024}, make([]float32, 2*1024*1024))
	_, err = c.SetPropertyRegion(ctx, id, 0, nil, []int{0, 0}, huge)
	if code, _ := messageOf(t, err); code != core.ParserLimitExceeded {
		t.Fatalf("a write above the node's limits: %v", err)
	}
	if elements, now := large.snapshot(); elements[0] != 0 || now != age {
		t.Fatal("a refused write changed the node")
	}
}

type readOnlyRegions struct {
	resource.Base
	Weights resource.Property[*data.Tensor[float32]] `esiur:"weights,readonly,regionwritable"`
}

func TestAReadOnlyPropertyCannotBeRegionWritable(t *testing.T) {
	node := host(t, ServerConfig{})
	err := node.warehouse.Put(context.Background(), "sys/readonly", &readOnlyRegions{})
	if err == nil || !strings.Contains(err.Error(), "Property `readOnlyRegions.Weights` is read-only and cannot be region writable.") {
		t.Fatalf("a read-only region writable property: %v", err)
	}
	// The marker is local to the node: it is not in the definition a peer receives.
	_, large := hostLarge(t, ServerConfig{})
	if !large.Instance().Type.Properties[0].RegionWritable || large.Instance().Type.Properties[1].RegionWritable {
		t.Fatal("the marker is on the wrong property")
	}
	for _, p := range large.Instance().Type.Info.Properties {
		if p.Flags != 0 {
			t.Fatalf("property %s carries flags %d", p.Name, p.Flags)
		}
	}
}

func TestARequestThisLibraryDoesNotKnowIsAnsweredNotSupported(t *testing.T) {
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	for _, action := range []uint8{0x16, 0x17} {
		_, err = c.Request(ctx, action, int64(1))
		var e *core.Error
		if !errors.As(err, &e) || e.Type != core.Management || e.Code != core.NotSupported ||
			e.Message != fmt.Sprintf("Request 0x%02X is not supported.", action) {
			t.Fatalf("request 0x%02X: %v", action, err)
		}
	}
	// A request of the protocol that is not ported yet keeps its own answer.
	_, err = c.Request(ctx, packet.ReattachResource, "sys/greeter", make([]byte, 16), uint64(0))
	if code, _ := messageOf(t, err); code != core.NotImplemented {
		t.Fatalf("reattach: %v", err)
	}
	// A pure client answers too: the peer does not wait.
	server := node.server.Connections()[0]
	_, err = server.Request(ctx, 0x16)
	if code, _ := messageOf(t, err); code != core.NotSupported {
		t.Fatalf("a client asked something it does not know: %v", err)
	}
}

// ---- the proxy's state machine, against a scripted peer ---------------------------------------

// scriptedPeer is the other end of a connection in a test: it records what the connection
// sends and is fed what the peer would answer.
type scriptedPeer struct {
	t      *testing.T
	c      *Connection
	mu     sync.Mutex
	sent   []packet.Packet
	closed bool
	seen   int
}

func (s *scriptedPeer) Start(Receiver)     {}
func (s *scriptedPeer) RemoteAddr() string { return "script" }
func (s *scriptedPeer) Established() bool  { s.mu.Lock(); defer s.mu.Unlock(); return !s.closed }
func (s *scriptedPeer) Close()             { s.mu.Lock(); s.closed = true; s.mu.Unlock() }
func (s *scriptedPeer) isClosed() bool     { s.mu.Lock(); defer s.mu.Unlock(); return s.closed }
func (s *scriptedPeer) Send(message []byte) {
	var p packet.Packet
	if n, err := p.Parse(message, 0, len(message), 0); err != nil || n != len(message) {
		s.t.Errorf("the connection sent what is no packet: %v", err)
		return
	}
	s.mu.Lock()
	s.sent = append(s.sent, p)
	s.mu.Unlock()
}

// next waits for the next request the connection sent and returns it with its arguments.
func (s *scriptedPeer) next(action uint8) (uint32, []any) {
	s.t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		s.mu.Lock()
		if s.seen < len(s.sent) {
			p := s.sent[s.seen]
			s.seen++
			s.mu.Unlock()
			if p.Method != packet.MethodRequest || p.Action != action {
				s.t.Fatalf("the connection sent method %d action 0x%02X, want request 0x%02X", p.Method, p.Action, action)
			}
			value, err := s.c.Decode(p.Tdu)
			if err != nil {
				s.t.Fatal(err)
			}
			args, isList := value.([]any)
			if !isList {
				args = []any{value}
			}
			return p.CallbackID, args
		}
		s.mu.Unlock()
		if time.Now().After(deadline) {
			s.t.Fatalf("the connection did not send request 0x%02X", action)
		}
		time.Sleep(time.Millisecond)
	}
}

// quiet reports that the connection has sent nothing that was not looked at.
func (s *scriptedPeer) quiet() bool {
	time.Sleep(20 * time.Millisecond)
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.seen == len(s.sent)
}

func (s *scriptedPeer) feed(message []byte, err error) {
	s.t.Helper()
	must(s.t, err)
	s.c.NetworkReceive(s, message)
}

func (s *scriptedPeer) reply(id uint32, values ...any) {
	s.t.Helper()
	var value any = values
	if len(values) == 1 {
		value = values[0]
	}
	s.feed(packet.ComposeReply(packet.ReplyCompleted, id, data.MustCompose(value)))
}

func (s *scriptedPeer) fail(id uint32, code core.ExceptionCode, message string) {
	s.t.Helper()
	s.feed(packet.ComposeReply(packet.ReplyExecutionError, id, data.MustCompose([]any{int(code), message})))
}

func (s *scriptedPeer) notify(action uint8, values ...any) {
	s.t.Helper()
	s.feed(packet.ComposeNotification(action, data.MustCompose(values)))
}

const scriptedID = uint32(7)

var scriptedGeneration = []byte{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}

// scripted is a proxy of a resource with a tensor property `weights` (index 0) and a string
// `label` (index 1), attached at revision 10 with a head of Float32[4,2] for the weights. A
// chunk is one row of 8 bytes and two chunk requests are outstanding at a time.
func scripted(t *testing.T) (*scriptedPeer, *RemoteResource) {
	t.Helper()
	c := NewConnection(Config{TensorChunkSize: 8, TensorFetchWindow: 2})
	peer := &scriptedPeer{t: t, c: c}
	c.Assign(peer)
	t.Cleanup(func() { c.NetworkClose(peer) })
	td := resource.NewTypeDef(&data.TypeDefInfo{ID: 99, Kind: data.KindResource, Name: "Scripted", Properties: []data.PropertyDefInfo{
		{MemberDefInfo: data.MemberDefInfo{Index: 0, Name: "weights"}, ValueType: data.T.AnyTensor(data.T.F32)},
		{MemberDefInfo: data.MemberDefInfo{Index: 1, Name: "label"}, ValueType: data.T.String},
	}})
	cursor, err := resource.CursorFromWire(scriptedGeneration, uint64(10))
	must(t, err)
	r := newRemoteResource(c, scriptedID, td, 99, cursor, "sys/scripted", 0)
	head, err := data.NewTensorHead(data.TruFloat32, 4, 2)
	must(t, err)
	r.setSnapshot(0, 10, time.Time{}, head)
	r.setSnapshot(1, 3, time.Time{}, "a")
	c.mu.Lock()
	c.attached[scriptedID] = r
	c.mu.Unlock()
	return peer, r
}

func rowOf(values ...float32) *data.Tensor[float32] {
	return data.MustTensor([]int{1, len(values)}, values)
}

func (s *scriptedPeer) modified(revision uint64, index int, value any) {
	s.notify(packet.PropertyModified, scriptedID, scriptedGeneration, revision, time.Now().UTC(), uint16(index), value)
}

func (s *scriptedPeer) regionModified(revision, base uint64, offset []uint32, value any) {
	s.notify(packet.PropertyRegionModified, scriptedID, scriptedGeneration, revision, time.Now().UTC(), uint16(0), base, offset, value)
}

// chunk checks that the next request is the read of one row and returns its callback id.
func (s *scriptedPeer) chunk(row, columns int) uint32 {
	s.t.Helper()
	id, args := s.next(packet.GetPropertyRegion)
	want := fmt.Sprint([]any{uint8(scriptedID), uint8(0), []uint32{uint32(row), 0}, []uint32{1, uint32(columns)}})
	if fmt.Sprint(args) != want {
		s.t.Fatalf("the connection asked for %v, want %s", args, want)
	}
	return id
}

type loading struct {
	done   chan struct{}
	tensor data.AnyTensor
	err    error
}

func startLoad(t *testing.T, r *RemoteResource) *loading {
	l := &loading{done: make(chan struct{})}
	go func() {
		defer close(l.done)
		l.tensor, l.err = r.LoadTensor(context.Background(), "weights", nil)
	}()
	return l
}

func (l *loading) wait(t *testing.T) {
	t.Helper()
	select {
	case <-l.done:
	case <-time.After(5 * time.Second):
		t.Fatal("the load did not end")
	}
}

func heldWeights(r *RemoteResource) []float32 {
	r.mu.Lock()
	defer r.mu.Unlock()
	if tensor, ok := r.values[0].(*data.Tensor[float32]); ok && tensor != nil {
		return append([]float32{}, tensor.Data...)
	}
	return nil
}

func TestALoadWritesWhatArrivesInTheOrderItArrives(t *testing.T) {
	peer, r := scripted(t)
	var changes recorder
	_, err := r.OnPropertyChange("weights", func(change PropertyChange) { changes.add(change) })
	must(t, err)
	if r.TensorState("weights") != TensorUnloaded {
		t.Fatal("a head is not unloaded")
	}
	load := startLoad(t, r)

	// Row-major order, and no more requests outstanding than the window allows.
	first, second := peer.chunk(0, 2), peer.chunk(1, 2)
	if !peer.quiet() {
		t.Fatal("more chunk requests are outstanding than the fetch window allows")
	}
	if r.TensorState("weights") != TensorLoading || r.Value("weights") != nil {
		t.Fatal("a tensor that is being filled is not loading")
	}
	peer.reply(first, uint64(10), rowOf(1, 1))
	third := peer.chunk(2, 2)

	// A region that touches a part not yet fetched is written, and later overwritten by a chunk
	// that already contains it; one that touches a part already fetched stays.
	peer.regionModified(11, 10, []uint32{3, 0}, rowOf(9, 9))
	peer.regionModified(12, 11, []uint32{0, 1}, data.MustTensor([]int{1, 1}, []float32{5}))
	peer.reply(second, uint64(12), rowOf(2, 2))
	fourth := peer.chunk(3, 2)
	peer.reply(third, uint64(12), rowOf(3, 3))
	select {
	case <-load.done:
		t.Fatal("the load ended before its last chunk")
	case <-time.After(20 * time.Millisecond):
	}
	peer.reply(fourth, uint64(12), rowOf(9, 9))
	load.wait(t)
	must(t, load.err)
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{1, 5, 2, 2, 3, 3, 9, 9}) {
		t.Fatalf("the tensor loaded is %v", got)
	}
	if load.tensor != r.Value("weights") || r.TensorState("weights") != TensorLoaded || r.TensorHead("weights") != nil || r.Age("weights") != 12 {
		t.Fatalf("after the load the property is %s at revision %d", r.TensorState("weights"), r.Age("weights"))
	}
	if !peer.quiet() {
		t.Fatal("the load asked for more than its chunks")
	}
	// Two regions while it loaded, whose value is nil, and one modification with the whole value.
	eventually(t, func() bool { return len(changes.get()) == 3 })
	told := changes.get()
	if c := told[0].(PropertyChange); c.Value != nil || c.Region == nil || !reflect.DeepEqual(c.RegionOffset, []int{3, 0}) || c.Age != 11 {
		t.Fatalf("the first region was told as %+v", c)
	}
	if c := told[2].(PropertyChange); c.Value != any(load.tensor) || c.Region != nil || c.Head != nil || c.Age != 12 {
		t.Fatalf("the end of the load was told as %+v", c)
	}

	// Loaded: a region is written into the tensor, as before.
	peer.regionModified(13, 12, []uint32{1, 0}, rowOf(7, 7))
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{1, 5, 7, 7, 3, 3, 9, 9}) {
		t.Fatalf("a region after the load gave %v", got)
	}
}

func TestAWholeValueEndsALoadAndItsLateRepliesAreDropped(t *testing.T) {
	peer, r := scripted(t)
	load := startLoad(t, r)
	first, second := peer.chunk(0, 2), peer.chunk(1, 2)
	peer.reply(first, uint64(10), rowOf(1, 1))
	third := peer.chunk(2, 2)

	// An inline value makes the property loaded; whoever waits for the tensor gets it.
	whole := data.MustTensor([]int{2, 2}, []float32{4, 4, 4, 4})
	peer.modified(11, 0, whole)
	load.wait(t)
	must(t, load.err)
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{4, 4, 4, 4}) || r.TensorState("weights") != TensorLoaded || r.TensorHead("weights") != nil {
		t.Fatalf("after a whole value the property holds %v and is %s", got, r.TensorState("weights"))
	}
	if !reflect.DeepEqual(floats(t, load.tensor), []float32{4, 4, 4, 4}) {
		t.Fatal("the load did not end with the whole value")
	}
	// Replies to requests of the ended load, successful or failed, are dropped.
	peer.reply(second, uint64(10), rowOf(2, 2))
	peer.fail(third, core.RuntimeException, "late")
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{4, 4, 4, 4}) || r.Age("weights") != 11 {
		t.Fatalf("a late reply changed the copy to %v", got)
	}
	if !peer.quiet() {
		t.Fatal("a late reply made the proxy ask for something")
	}
}

func TestAHeadEndsALoadAndStartsANewOne(t *testing.T) {
	peer, r := scripted(t)
	load := startLoad(t, r)
	first, second := peer.chunk(0, 2), peer.chunk(1, 2)

	// A new tensor, of another shape, that does not fit either: a head. The tensor is still
	// wanted, so a new load starts.
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 2)
	peer.modified(11, 0, head)
	a, b := peer.chunk(0, 2), peer.chunk(1, 2)
	if r.TensorState("weights") != TensorLoading || r.TensorHead("weights").String() != "Tensor<Float32>[2,2]" {
		t.Fatalf("after a head the property is %s with %v", r.TensorState("weights"), r.TensorHead("weights"))
	}
	// Replies of the first load are dropped by their load, also ones that would fit.
	peer.reply(first, uint64(11), rowOf(8, 8))
	peer.reply(second, uint64(11), rowOf(8, 8))
	peer.reply(a, uint64(11), rowOf(1, 2))
	select {
	case <-load.done:
		t.Fatal("a reply of an ended load completed the new one")
	case <-time.After(20 * time.Millisecond):
	}
	peer.reply(b, uint64(11), rowOf(3, 4))
	load.wait(t)
	must(t, load.err)
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{1, 2, 3, 4}) || r.Age("weights") != 11 {
		t.Fatalf("the second load gave %v at revision %d", got, r.Age("weights"))
	}

	// LoadTensor keeps the property loaded: a later head for it loads too, and the previous
	// tensor stays readable until the new one is complete.
	head, _ = data.NewTensorHead(data.TruFloat32, 1, 2)
	peer.modified(12, 0, head)
	again := peer.chunk(0, 2)
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{1, 2, 3, 4}) || r.TensorState("weights") != TensorLoading {
		t.Fatalf("while the new tensor loads the property holds %v", got)
	}
	peer.reply(again, uint64(12), rowOf(7, 7))
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{7, 7}) || r.TensorState("weights") != TensorLoaded {
		t.Fatalf("the new tensor is %v", got)
	}

	// A value that is no tensor ends a load too, and tells whoever waits.
	head, _ = data.NewTensorHead(data.TruFloat32, 1, 2)
	peer.modified(13, 0, head)
	peer.chunk(0, 2)
	waiting := startLoad(t, r)
	eventually(t, func() bool { r.mu.Lock(); defer r.mu.Unlock(); return len(r.loadWaiters[0]) == 1 })
	peer.modified(14, 0, nil)
	waiting.wait(t)
	if waiting.err == nil || waiting.err.Error() != "The property no longer holds a tensor." {
		t.Fatalf("a load of a property that lost its tensor: %v", waiting.err)
	}
}

func TestAChunkOfAnotherAgeAbandonsTheLoadAndAsksForTheWholeState(t *testing.T) {
	peer, r := scripted(t)
	load := startLoad(t, r)
	first, second := peer.chunk(0, 2), peer.chunk(1, 2)

	// The chunk was read at revision 11 and the proxy holds 10: a notification was lost.
	peer.reply(first, uint64(11), rowOf(1, 1))
	detach, _ := peer.next(packet.DetachResource)
	r.mu.Lock()
	abandoned, marked := r.loads[0] == nil, r.unsynchronized[0]
	r.mu.Unlock()
	if !abandoned || marked != 11 || r.TensorState("weights") != TensorUnloaded {
		t.Fatalf("after a chunk of another age the load is still there (%v) and the property marked at %d", !abandoned, marked)
	}
	// A reply of the abandoned load changes nothing and asks for nothing.
	peer.reply(second, uint64(10), rowOf(2, 2))
	if !peer.quiet() {
		t.Fatal("the abandoned load went on")
	}

	// The whole state brings a head, which starts the load again for whoever waits for it.
	peer.reply(detach)
	attach, _ := peer.next(packet.AttachResource)
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 2)
	var snapshot []byte
	for _, part := range []any{uint64(11), time.Now().UTC(), head, uint64(3), time.Now().UTC(), "a"} {
		snapshot = append(snapshot, data.MustCompose(part)...)
	}
	peer.reply(attach, uint64(99), scriptedGeneration, uint64(11), "sys/scripted", uint8(0), snapshot)
	a, b := peer.chunk(0, 2), peer.chunk(1, 2)
	peer.reply(a, uint64(11), rowOf(1, 1))
	peer.reply(b, uint64(11), rowOf(2, 2))
	load.wait(t)
	must(t, load.err)
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{1, 1, 2, 2}) || r.Age("weights") != 11 {
		t.Fatalf("the load after the whole state gave %v at revision %d", got, r.Age("weights"))
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.resynchronizing || len(r.unsynchronized) != 0 {
		t.Fatal("the proxy still waits for the whole state")
	}
}

func TestAChunkThatFailsFailsTheLoad(t *testing.T) {
	peer, r := scripted(t)
	load := startLoad(t, r)
	first, _ := peer.chunk(0, 2), peer.chunk(1, 2)
	peer.fail(first, core.RuntimeException, "Property `weights` holds no tensor to take a region of.")
	load.wait(t)
	if code, message := messageOf(t, load.err); code != core.RuntimeException || message != "Property `weights` holds no tensor to take a region of." {
		t.Fatalf("the load failed with %v", load.err)
	}
	if r.TensorState("weights") != TensorUnloaded || r.Value("weights") != nil {
		t.Fatal("a failed load left the property loading")
	}
	// Unloading ends a load in flight, whose callers get an error.
	load = startLoad(t, r)
	peer.chunk(0, 2)
	peer.chunk(1, 2)
	must(t, r.UnloadTensor("weights"))
	load.wait(t)
	if load.err == nil || load.err.Error() != "Property `weights` was unloaded." {
		t.Fatalf("an unloaded load ended with %v", load.err)
	}
	// A connection that closes fails it too.
	load = startLoad(t, r)
	peer.chunk(0, 2)
	peer.chunk(1, 2)
	peer.c.NetworkClose(peer)
	load.wait(t)
	if code, _ := messageOf(t, load.err); code != core.HostNotReachable {
		t.Fatalf("a load on a closed connection ended with %v", load.err)
	}
}

func TestARegionThatCarriesAHead(t *testing.T) {
	peer, r := scripted(t)
	var changes recorder
	_, err := r.OnPropertyChange("weights", func(change PropertyChange) { changes.add(change) })
	must(t, err)
	box, _ := data.NewTensorHead(data.TruFloat32, 2, 2)

	// Unloaded: the proxy takes the revision, and the consumer is told where and how much.
	peer.regionModified(11, 10, []uint32{1, 0}, box)
	if r.Age("weights") != 11 || r.TensorState("weights") != TensorUnloaded || !peer.quiet() {
		t.Fatal("a region head on an unloaded property did more than advance the age")
	}
	eventually(t, func() bool { return len(changes.get()) == 1 })
	if c := changes.get()[0].(PropertyChange); c.Value != nil || c.Region != nil || c.Head.String() != "Tensor<Float32>[2,2]" || !reflect.DeepEqual(c.RegionOffset, []int{1, 0}) {
		t.Fatalf("a region head was told as %+v", c)
	}
	// With its elements, an unloaded property hands them to the consumer and keeps nothing.
	peer.regionModified(12, 11, []uint32{0, 0}, rowOf(6, 6))
	eventually(t, func() bool { return len(changes.get()) == 2 })
	if c := changes.get()[1].(PropertyChange); c.Value != nil || c.Region == nil || !reflect.DeepEqual(floats(t, c.Region.Value), []float32{6, 6}) || r.Value("weights") != nil {
		t.Fatalf("a region for an unloaded property was told as %+v", c)
	}

	// Loaded: the box is fetched in chunks into the tensor held.
	load := startLoad(t, r)
	ids := []uint32{peer.chunk(0, 2), peer.chunk(1, 2)}
	peer.reply(ids[0], uint64(12), rowOf(0, 0))
	ids = append(ids, peer.chunk(2, 2))
	peer.reply(ids[1], uint64(12), rowOf(1, 1))
	ids = append(ids, peer.chunk(3, 2))
	peer.reply(ids[2], uint64(12), rowOf(2, 2))
	peer.reply(ids[3], uint64(12), rowOf(3, 3))
	load.wait(t)
	must(t, load.err)
	held := r.Value("weights")
	peer.regionModified(13, 12, []uint32{1, 0}, box)
	a, b := peer.chunk(1, 2), peer.chunk(2, 2)
	if r.TensorState("weights") != TensorLoading || r.Value("weights") != held || r.Age("weights") != 13 {
		t.Fatal("while a box is fetched the property is not loading over the tensor it holds")
	}
	// A region meanwhile is written into the same tensor, under the same check.
	peer.reply(a, uint64(13), rowOf(7, 7))
	peer.regionModified(14, 13, []uint32{0, 0}, rowOf(5, 5))
	peer.reply(b, uint64(14), rowOf(8, 8))
	if got := heldWeights(r); !reflect.DeepEqual(got, []float32{5, 5, 7, 7, 8, 8, 3, 3}) || r.TensorState("weights") != TensorLoaded {
		t.Fatalf("after the box the tensor is %v and the property %s", got, r.TensorState("weights"))
	}
	if now := r.Value("weights"); now == held || &now.(*data.Tensor[float32]).Data[0] != &held.(*data.Tensor[float32]).Data[0] {
		t.Fatal("after the box the property is not a new tensor over the same elements")
	}

	// A box that cannot be fetched makes the proxy ask for the whole state.
	peer.regionModified(15, 14, []uint32{0, 0}, box)
	a, _ = peer.chunk(0, 2), peer.chunk(1, 2)
	peer.fail(a, core.ParserLimitExceeded, "too large")
	peer.next(packet.DetachResource)
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, marked := r.unsynchronized[0]; !marked || r.loads[0] != nil {
		t.Fatal("a box that could not be fetched left the copy trusted")
	}
}

func TestARegionThatDoesNotFitAHeadAsksForTheWholeState(t *testing.T) {
	for name, send := range map[string]func(peer *scriptedPeer){
		"another base":      func(peer *scriptedPeer) { peer.regionModified(11, 9, []uint32{0, 0}, rowOf(1, 1)) },
		"outside the shape": func(peer *scriptedPeer) { peer.regionModified(11, 10, []uint32{4, 0}, rowOf(1, 1)) },
		"another element type": func(peer *scriptedPeer) {
			peer.regionModified(11, 10, []uint32{0, 0}, data.MustTensor([]int{1, 2}, []int16{1, 1}))
		},
		"a head outside the shape": func(peer *scriptedPeer) {
			head, _ := data.NewTensorHead(data.TruFloat32, 5, 2)
			peer.regionModified(11, 10, []uint32{0, 0}, head)
		},
		"no tensor": func(peer *scriptedPeer) { peer.regionModified(11, 10, []uint32{0, 0}, "x") },
	} {
		peer, r := scripted(t)
		send(peer)
		peer.next(packet.DetachResource)
		r.mu.Lock()
		marked, age := r.unsynchronized[0], r.ages[0]
		r.mu.Unlock()
		if marked != 11 || age != 10 {
			t.Fatalf("%s: marked at %d, age %d", name, marked, age)
		}
	}
	// A head the declaration does not accept is dropped like a value it does not accept.
	peer, r := scripted(t)
	r.typeDef.PropertyAt(0).ValueType = data.T.Tensor(data.T.F32, data.Free, 2)
	head, _ := data.NewTensorHead(data.TruFloat32, 2, 3)
	peer.modified(11, 0, head)
	peer.next(packet.DetachResource)
	if r.Age("weights") != 10 || r.TensorHead("weights").String() != "Tensor<Float32>[4,2]" {
		t.Fatal("a head that breaks the declaration was taken")
	}
}

// A head is valid as the value of a property notification and nowhere else in it. Anywhere
// else, in an item before the value, in the value of an event or inside the value of a
// property, it is a value that cannot be decoded: the notification is dropped and the
// connection stays open (docs/tensor-arguments.md, "Where a head is valid"; see
// TestANotificationWhoseValueCannotBeDecodedIsDropped).
func TestAHeadOutsideTheStateOfAPropertyIsNeverTaken(t *testing.T) {
	head, _ := data.NewTensorHead(data.TruFloat32, 4, 2)
	now := time.Now().UTC()
	for name, c := range map[string]struct {
		send   func(peer *scriptedPeer)
		closes bool
	}{
		"as the value of an event": {func(peer *scriptedPeer) {
			peer.notify(packet.EventOccurred, scriptedID, scriptedGeneration, uint64(11), now, uint16(0), head)
		}, false},
		"as the offset of a region": {func(peer *scriptedPeer) {
			peer.notify(packet.PropertyRegionModified, scriptedID, scriptedGeneration, uint64(11), now, uint16(0), uint64(10), head, rowOf(1, 1))
		}, false},
		"as the index of a member": {func(peer *scriptedPeer) {
			peer.notify(packet.PropertyModified, scriptedID, scriptedGeneration, uint64(11), now, head, rowOf(1, 1))
		}, false},
		"as the resource": {func(peer *scriptedPeer) {
			peer.notify(packet.EventOccurred, head, scriptedGeneration, uint64(11), now, uint16(0), "x")
		}, false},
		"inside the value of a property": {func(peer *scriptedPeer) {
			peer.notify(packet.PropertyModified, scriptedID, scriptedGeneration, uint64(11), now, uint16(0), []any{head})
		}, false},
	} {
		peer, r := scripted(t)
		c.send(peer)
		if peer.isClosed() != c.closes || r.Age("weights") != 10 {
			t.Fatalf("a head %s: closed %v, age %d", name, peer.isClosed(), r.Age("weights"))
		}
	}
	// And as a reply: the value of GetPropertyRegion is never a head.
	peer, r := scripted(t)
	load := startLoad(t, r)
	first, _ := peer.chunk(0, 2), peer.chunk(1, 2)
	row, _ := data.NewTensorHead(data.TruFloat32, 1, 2)
	peer.reply(first, uint64(10), row)
	load.wait(t)
	if code, _ := messageOf(t, load.err); code != core.ParseError {
		t.Fatalf("a head as the answer to a region read: %v", load.err)
	}
}
