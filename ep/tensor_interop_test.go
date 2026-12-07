package ep

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
)

// Tensors beyond one packet and region writes against a real esiur-ts peer, in both directions
// (see interop_test.go for when these tests run). tools/ts-test-server.mjs hosts sys/large and
// tools/ts-tensor-client.mjs is the esiur-ts client of a Go node.

// tsLargeElements is the tensor sys/large of the esiur-ts server starts with.
func tsLargeElements() []float32 {
	elements := make([]float32, largeRows*largeColumns)
	for i := range elements {
		elements[i] = float32(i) / 4
	}
	return elements
}

func rowFilled(value float32) *data.Tensor[float32] {
	row := data.MustTensor([]int{1, largeColumns}, make([]float32, largeColumns))
	for i := range row.Data {
		row.Data[i] = value
	}
	return row
}

func rowCounting(from float32) *data.Tensor[float32] {
	row := data.MustTensor([]int{1, largeColumns}, make([]float32, largeColumns))
	for i := range row.Data {
		row.Data[i] = from + float32(i)
	}
	return row
}

// floatsHex is how tools/ts-tensor-client.mjs reports elements: their little-endian bytes.
func floatsHex(elements []float32) string {
	raw := make([]byte, 4*len(elements))
	for i, v := range elements {
		binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(v))
	}
	return hex.EncodeToString(raw)
}

func sameFloats(t *testing.T, what string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s has %d elements, want %d", what, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s: element %d is %v, want %v", what, i, got[i], want[i])
		}
	}
}

type changeLog struct {
	mu      sync.Mutex
	changes []PropertyChange
}

func (l *changeLog) add(change PropertyChange) {
	l.mu.Lock()
	l.changes = append(l.changes, change)
	l.mu.Unlock()
}

func (l *changeLog) get() []PropertyChange {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]PropertyChange{}, l.changes...)
}

// tsLargeRow asks the esiur-ts node for its own elements of a row and the revision it is at.
func tsLargeRow(t *testing.T, large *RemoteResource, row int) ([]float32, uint64) {
	t.Helper()
	ctx := timeout(t)
	elements, err := large.Invoke(ctx, "row", int32(row))
	must(t, err)
	age, err := large.Invoke(ctx, "age")
	must(t, err)
	var revision uint64
	fmt.Sscan(fmt.Sprint(age), &revision)
	return floats(t, elements), revision
}

func TestGoClientUsesTheLargeTensorOfAnEsiurTsServer(t *testing.T) {
	server := startTsServer(t)
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), smallClient(0))
	must(t, err)
	defer c.Close()
	large, err := c.Get(ctx, "sys/large")
	must(t, err)
	want := tsLargeElements()

	// 65536 bytes are above the 16 KiB this client allows: a head, and what fits is there.
	head := large.TensorHead("weights")
	if head == nil || head.String() != "Tensor<Float32>[64,256]" || head.ByteLength() != largeBytes ||
		large.Value("weights") != nil || large.TensorState("weights") != TensorUnloaded {
		t.Fatalf("weights attached as %v with the head %v (%s)", large.Value("weights"), head, large.TensorState("weights"))
	}
	if got := data.AsTensor(large.Value("plain")); got == nil || got.String() != "Tensor<Float32>[2,3]" || large.TensorHead("plain") != nil {
		t.Fatalf("plain %v", large.Value("plain"))
	}

	// A region of the unloaded tensor.
	row, err := large.GetRegion(ctx, "weights", []int{3, 0}, []int{1, largeColumns})
	must(t, err)
	if got := data.AsTensor(row).String(); got != "Tensor<Float32>[1,256]" {
		t.Fatalf("the region is %s", got)
	}
	sameFloats(t, "row 3", floats(t, row), want[3*largeColumns:4*largeColumns])
	if large.TensorState("weights") != TensorUnloaded {
		t.Fatal("reading a region loaded the tensor")
	}
	// A region the reply cannot carry to this client is refused by the node.
	if _, err := large.GetRegion(ctx, "weights", []int{0, 0}, []int{largeRows, largeColumns}); err == nil {
		t.Fatal("a region above the client's allocation limit was sent")
	} else if code, message := messageOf(t, err); code != core.ParserLimitExceeded {
		t.Fatalf("a region above the client's allocation limit: %s %q", code, message)
	}

	// The whole tensor, in chunks of the 16 KiB this client allows.
	var mu sync.Mutex
	var progress [][2]int64
	loaded, err := large.LoadTensor(ctx, "weights", func(done, total int64) {
		mu.Lock()
		progress = append(progress, [2]int64{done, total})
		mu.Unlock()
	})
	must(t, err)
	sameFloats(t, "the tensor loaded", floats(t, loaded), want)
	if large.Value("weights") != any(loaded) || large.TensorHead("weights") != nil || large.TensorState("weights") != TensorLoaded {
		t.Fatal("the tensor loaded is not the one the property holds")
	}
	eventually(t, func() bool { mu.Lock(); defer mu.Unlock(); return len(progress) == 4 })
	mu.Lock()
	if last := progress[len(progress)-1]; last != [2]int64{largeBytes, largeBytes} {
		t.Fatalf("progress ended at %v", last)
	}
	mu.Unlock()

	// A region write is applied by the node and comes back as a region update.
	var seen changeLog
	_, err = large.OnPropertyChange("weights", seen.add)
	must(t, err)
	written := rowCounting(1000)
	revision, err := large.SetRegion(ctx, "weights", []int{5, 0}, written)
	must(t, err)
	eventually(t, func() bool { return large.Age("weights") == revision })
	changes := seen.get()
	if len(changes) != 1 || changes[0].Region == nil || changes[0].Head != nil || changes[0].Age != revision ||
		!reflect.DeepEqual(changes[0].RegionOffset, []int{5, 0}) || changes[0].Region.Value.String() != "Tensor<Float32>[1,256]" {
		t.Fatalf("the write came back as %+v", changes)
	}
	copy(want[5*largeColumns:], written.Data)
	sameFloats(t, "the copy after the write", weightsOf(t, large), want)
	nodeRow, nodeAge := tsLargeRow(t, large, 5)
	sameFloats(t, "the node's row 5", nodeRow, written.Data)
	if nodeAge != revision {
		t.Fatalf("the write was given revision %d and the node is at %d", revision, nodeAge)
	}

	// A conditional write: taken with the age of the copy, refused with an older one.
	threes := rowFilled(3)
	second, err := large.SetRegionAt(ctx, "weights", []int{6, 0}, threes, revision)
	must(t, err)
	if second <= revision {
		t.Fatalf("the conditional write was given revision %d after %d", second, revision)
	}
	eventually(t, func() bool { return large.Age("weights") == second })
	copy(want[6*largeColumns:], threes.Data)
	_, err = large.SetRegionAt(ctx, "weights", []int{7, 0}, threes, revision)
	code, message := messageOf(t, err)
	if code != core.RevisionConflict || message != fmt.Sprintf("Property `weights` is at revision %d and the write builds on revision %d.", second, revision) {
		t.Fatalf("a write that lost: %s %q", code, message)
	}

	// Refusals: a property that is not region writable, and the resource's own say.
	_, err = large.SetRegion(ctx, "plain", []int{0, 0}, data.MustTensor([]int{1, 3}, []float32{1, 2, 3}))
	if code, message := messageOf(t, err); code != core.RuntimeException || message != "Property `plain` does not accept region writes." {
		t.Fatalf("a write to a property that is not region writable: %s %q", code, message)
	}
	_, err = large.SetRegion(ctx, "weights", []int{8, 0}, rowFilled(-1))
	if code, message := messageOf(t, err); code != core.RuntimeException || message != "Not today." {
		t.Fatalf("a write the resource refuses: %s %q", code, message)
	}
	if nodeRow, nodeAge := tsLargeRow(t, large, 7); nodeAge != second || nodeRow[0] != want[7*largeColumns] {
		t.Fatalf("a refused write changed the node: revision %d, row 7 starts with %v", nodeAge, nodeRow[0])
	}

	// The copy stays live: a region the node publishes on its own.
	_, err = large.Invoke(ctx, "fillRow", int32(20), float32(9))
	must(t, err)
	copy(want[20*largeColumns:], rowFilled(9).Data)
	eventually(t, func() bool { return large.Age("weights") == second+1 })
	sameFloats(t, "the copy after the node's own region", weightsOf(t, large), want)
}

func TestTheInlineLimitOfAnEsiurTsServerMakesATensorAHead(t *testing.T) {
	server := startTsServerWith(t, map[string]any{"inlineTensorLimit": 1024})
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), Config{})
	must(t, err)
	defer c.Close()
	large, err := c.Get(ctx, "sys/large")
	must(t, err)

	// This client would take the 64 KiB; the node sends above 1 KiB as a head.
	head := large.TensorHead("weights")
	if head == nil || head.String() != "Tensor<Float32>[64,256]" || large.Value("weights") != nil {
		t.Fatalf("weights attached as %v with the head %v", large.Value("weights"), head)
	}
	if got := data.AsTensor(large.Value("plain")); got == nil || got.String() != "Tensor<Float32>[2,3]" {
		t.Fatalf("plain %v", large.Value("plain"))
	}
	calls := 0
	var mu sync.Mutex
	loaded, err := large.LoadTensor(ctx, "weights", func(done, total int64) { mu.Lock(); calls++; mu.Unlock() })
	must(t, err)
	sameFloats(t, "the tensor loaded", floats(t, loaded), tsLargeElements())
	// One chunk: the chunk size of this client is 1 MiB.
	eventually(t, func() bool { mu.Lock(); defer mu.Unlock(); return calls == 1 })

	// A region of 1 KiB is at the limit and comes with its elements; one of 2 KiB comes as a
	// head and is fetched into the loaded tensor.
	want := tsLargeElements()
	_, err = large.SetRegion(ctx, "weights", []int{5, 0}, rowCounting(1000))
	must(t, err)
	copy(want[5*largeColumns:], rowCounting(1000).Data)
	two := data.MustTensor([]int{2, largeColumns}, make([]float32, 2*largeColumns))
	for i := range two.Data {
		two.Data[i] = 7
	}
	revision, err := large.SetRegion(ctx, "weights", []int{10, 0}, two)
	must(t, err)
	copy(want[10*largeColumns:], two.Data)
	eventually(t, func() bool {
		return large.Age("weights") == revision && large.TensorState("weights") == TensorLoaded
	})
	sameFloats(t, "the copy after the writes", weightsOf(t, large), want)
}

// tsTensorClient runs tools/ts-tensor-client.mjs against a Go node and returns its first report.
func tsTensorClient(t *testing.T, node *hostedNode, options map[string]any) (*nodeProcess, map[string]any) {
	t.Helper()
	root := tsRoot(t)
	raw, _ := json.Marshal(options)
	client := startNode(t, filepath.Join("..", "tools", "ts-tensor-client.mjs"), fmt.Sprint(portOf(node.ws)), root, string(raw))
	attached := client.next(t)
	if attached["phase"] != "attached" {
		t.Fatalf("client reported %v", attached)
	}
	return client, attached
}

// hostTsLarge hosts sys/large with the elements the esiur-ts server has, refusing negative rows.
func hostTsLarge(t *testing.T, cfg ServerConfig) (*hostedNode, *Large) {
	t.Helper()
	tsRoot(t)
	node, large := hostLarge(t, cfg)
	large.mu.Lock()
	large.refuseNegative = true
	large.mu.Unlock()
	must(t, large.Instance().UpdateRegion("weights", []int{0, 0}, []int{largeRows, largeColumns}, func() {
		copy(large.Weights.Get().Data, tsLargeElements())
	}))
	return node, large
}

func TestEsiurTsClientUsesTheLargeTensorOfAGoServer(t *testing.T) {
	node, large := hostTsLarge(t, ServerConfig{})
	want, initialAge := large.snapshot()
	client, report := tsTensorClient(t, node, map[string]any{"maximumAllocationSize": clientAllocationLimit})
	object := func(key string) map[string]any {
		t.Helper()
		m, ok := report[key].(map[string]any)
		if !ok {
			t.Fatalf("%s = %#v", key, report[key])
		}
		return m
	}
	check := func(what string, got, want any) {
		t.Helper()
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s = %#v, want %#v", what, got, want)
		}
	}
	refusal := func(key string, code core.ExceptionCode, message string) {
		t.Helper()
		m := object(key)
		check(key+" type", m["type"], float64(core.Exception))
		check(key+" code", m["code"], float64(code))
		check(key+" message", m["message"], message)
	}

	// The attach: a head and no elements, and what fits is there.
	head := object("head")
	check("head type", head["type"], "Tensor<Float32>[64,256]")
	check("head bytes", head["bytes"], float64(largeBytes))
	check("unloaded", report["unloaded"], true)
	check("plain", report["plain"], "Tensor<Float32>[2,3]")
	check("plainHead", report["plainHead"], true)

	// A region of the unloaded tensor.
	region := object("region")
	check("region type", region["type"], "Tensor<Float32>[1,256]")
	check("region elements", region["elements"], floatsHex(want[3*largeColumns:4*largeColumns]))
	check("stillUnloaded", report["stillUnloaded"], true)
	if outside := object("outside"); !strings.Contains(fmt.Sprint(outside["message"]), "has no region of size") {
		t.Errorf("outside = %#v", outside)
	}

	// The whole tensor, in chunks of the 16 KiB the client allows.
	loaded := object("loaded")
	check("loaded type", loaded["type"], "Tensor<Float32>[64,256]")
	check("loaded elements", loaded["elements"], floatsHex(want))
	check("loaded same", loaded["same"], true)
	check("headAfterLoad", report["headAfterLoad"], true)
	progress, _ := report["progress"].([]any)
	if len(progress) != 4 || !reflect.DeepEqual(progress[len(progress)-1], []any{float64(largeBytes), float64(largeBytes)}) {
		t.Errorf("progress = %#v", report["progress"])
	}

	// The region write: applied here, given the next revision, and back as a region update.
	write := object("write")
	check("write ageBefore", write["ageBefore"], float64(initialAge))
	check("write revision", write["revision"], float64(initialAge+1))
	check("write arrived", write["arrived"], true)
	check("write changes", write["changes"], []any{map[string]any{
		"age": float64(initialAge + 1), "offset": []any{float64(5), float64(0)}, "region": "Tensor<Float32>[1,256]", "head": nil,
	}})
	check("write row", write["row"], floatsHex(rowCounting(1000).Data))
	copy(want[5*largeColumns:], rowCounting(1000).Data)

	// The conditional writes.
	conditional := object("conditional")
	check("conditional revision", conditional["revision"], float64(initialAge+2))
	check("conditional age", conditional["age"], float64(initialAge+2))
	copy(want[6*largeColumns:], rowFilled(3).Data)
	refusal("conflict", core.RevisionConflict,
		fmt.Sprintf("Property `weights` is at revision %d and the write builds on revision %d.", initialAge+2, initialAge+1))

	// The refusals.
	refusal("notWritable", core.RuntimeException, "Property `plain` does not accept region writes.")
	refusal("resourceRefuses", core.RuntimeException, "Not today.")
	check("ageAfterRefusals", report["ageAfterRefusals"], float64(initialAge+2))

	// Nothing but the two writes that were taken has changed here.
	elements, age := large.snapshot()
	if age != initialAge+2 {
		t.Errorf("the node is at revision %d, want %d", age, initialAge+2)
	}
	sameFloats(t, "the node's tensor", elements, want)
	if got := floats(t, large.Plain.Get()); !reflect.DeepEqual(got, make([]float32, 6)) {
		t.Errorf("a refused write changed plain: %v", got)
	}
	large.mu.Lock()
	writes := large.regionWrites
	large.mu.Unlock()
	if writes != 2 {
		t.Errorf("the resource saw %d region writes", writes)
	}

	// The client's copy stays live: regions this node publishes on its own.
	must(t, large.fillRows(20, 1, 9))
	must(t, large.fillRows(40, 2, -4))
	elements, age = large.snapshot()
	fmt.Fprintln(client.stdin, "go")
	final := client.next(t)
	check("final age", final["age"], float64(age))
	check("final elements", final["elements"], floatsHex(elements))
}

func TestTheInlineLimitOfAGoServerMakesATensorAHeadForAnEsiurTsClient(t *testing.T) {
	node, large := hostTsLarge(t, ServerConfig{InlineTensorLimit: 1024})
	want, initialAge := large.snapshot()
	// The client's own limits would take the 64 KiB, and it loads in chunks of 8 KiB.
	client, report := tsTensorClient(t, node, map[string]any{"tensorChunkSize": 8 * 1024})
	head, _ := report["head"].(map[string]any)
	if head["type"] != "Tensor<Float32>[64,256]" || report["unloaded"] != true || report["plain"] != "Tensor<Float32>[2,3]" {
		t.Fatalf("the client attached to %#v (unloaded %v, plain %v)", report["head"], report["unloaded"], report["plain"])
	}
	loaded, _ := report["loaded"].(map[string]any)
	if loaded["elements"] != floatsHex(want) {
		t.Error("the tensor the client loaded is not the node's")
	}
	if progress, _ := report["progress"].([]any); len(progress) != 8 {
		t.Errorf("progress = %#v", report["progress"])
	}
	if conflict, _ := report["conflict"].(map[string]any); conflict["code"] != float64(core.RevisionConflict) {
		t.Errorf("conflict = %#v", report["conflict"])
	}

	// A region above the limit goes out as a head; the client fetches it into its copy.
	must(t, large.fillRows(30, 4, 6))
	elements, age := large.snapshot()
	if age != initialAge+3 {
		t.Fatalf("the node is at revision %d", age)
	}
	fmt.Fprintln(client.stdin, "go")
	final := client.next(t)
	if final["age"] != float64(age) || final["elements"] != floatsHex(elements) {
		t.Errorf("the client's copy at revision %v is not the node's tensor at %d", final["age"], age)
	}
}
