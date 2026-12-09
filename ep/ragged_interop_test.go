package ep

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/esiur/esiur-go/data"
)

// Ragged tensors (docs/tensor-ragged.md) with a real esiur-ts peer, in both directions (see
// interop_test.go for when these tests run). tools/ts-test-server.mjs hosts sys/corpus;
// tools/ts-test-client.mjs, with {ragged}, uses the sys/corpus of a Go node.

func floatRowsOf(t *testing.T, value any) (offsets []uint32, values []float32) {
	t.Helper()
	r, ok := value.(*data.RaggedTensor[float32])
	if !ok || r == nil {
		t.Fatalf("%#v is not a ragged value of Float32", value)
	}
	return r.Offsets[0], r.Values.Data
}

func countingFloats(from, count int) []float32 {
	out := make([]float32, count)
	for i := range out {
		out[i] = float32(from + i)
	}
	return out
}

func TestAGoClientUsesTheRaggedTensorsOfAnEsiurTsNode(t *testing.T) {
	server := startTsServer(t)
	ctx := timeout(t)
	c, err := Connect(ctx, fmt.Sprintf("ws://127.0.0.1:%d", server.Port), smallClient(0))
	must(t, err)
	defer c.Close()
	corpus, err := c.Get(ctx, "sys/corpus")
	must(t, err)

	declared := map[string]string{}
	for _, p := range corpus.TypeDef().Properties {
		declared[p.Name] = p.ValueType.String()
	}
	if declared["tokens"] != "Ragged<Int32>[*,~]?" && declared["tokens"] != "Ragged<Int32>[*,~]" ||
		declared["large"] != "Ragged<Float32>[*,~,256]?" && declared["large"] != "Ragged<Float32>[*,~,256]" {
		t.Fatalf("declared %v", declared)
	}

	// A small ragged property arrives inline; a region of its values tensor is applied to it.
	if got := raggedRows(t, corpus.Value("tokens")); !reflect.DeepEqual(got, [][]int32{{0, 1, 2}, {3}}) {
		t.Fatalf("tokens %v", got)
	}
	_, err = corpus.Invoke(ctx, "fillTokens", int32(1), int32(2), int32(9))
	must(t, err)
	eventually(t, func() bool {
		rows, ok := corpus.Value("tokens").(*data.RaggedTensor[int32])
		return ok && reflect.DeepEqual(rows.Values.Data, []int32{0, 9, 9, 3})
	})

	// SetRows keeps the row lengths and lands in the node's rows.
	_, err = corpus.SetRows(ctx, "tokens", 1, corpusRows(40, 1))
	must(t, err)
	rows, err := corpus.Invoke(ctx, "rows")
	must(t, err)
	if fmt.Sprint(rows) != "[[0 9 9] [40]]" {
		t.Fatalf("the node has %v", rows)
	}
	_, err = corpus.SetRows(ctx, "tokens", 0, corpusRows(0, 2))
	errorIs(t, err, "Item [0] has 2 entries where the offsets of `tokens` give 3; SetRows keeps the row lengths.")

	// A whole value changes the offsets.
	_, err = corpus.Invoke(ctx, "setTokens", int32(100), []int32{1, 0, 2})
	must(t, err)
	eventually(t, func() bool {
		rows, ok := corpus.Value("tokens").(*data.RaggedTensor[int32])
		return ok && rows.RowCount() == 3
	})
	got, err := corpus.GetRows(ctx, "tokens", 1, 2)
	must(t, err)
	if rows := raggedRows(t, got); !reflect.DeepEqual(rows, [][]int32{{}, {101, 102}}) {
		t.Fatalf("rows %v", rows)
	}

	// A ragged property above this client's limits arrives as a head with its offsets.
	head := corpus.TensorHead("large")
	if head == nil || head.Ragged == nil || head.DescribeWithValues() != "Ragged<Float32>[4,~,256] with values Tensor<Float32>[40,256]" {
		t.Fatalf("large arrived as %v, head %v", corpus.Value("large"), head)
	}
	// Rows 0 and 1 are one run of 10 KiB, within this client's limits.
	run, err := corpus.GetRows(ctx, "large", 0, 2)
	must(t, err)
	offsets, values := floatRowsOf(t, run)
	if !reflect.DeepEqual(offsets, []uint32{0, 10, 10}) || !reflect.DeepEqual(values, countingFloats(0, 10*256)) {
		t.Fatalf("rows 0 and 1 are %v and %d elements", offsets, len(values))
	}
	_, err = corpus.GetRows(ctx, "large", 3, 2)
	errorIs(t, err, "Property `large` has 4 rows; GetRows cannot read 2 rows from row 3.")
	_, err = corpus.GetRegion(ctx, "large", []int{39, 0}, []int{2, 1})
	errorIs(t, err, "Property `large` is Ragged<Float32>[4,~,256] with values Tensor<Float32>[40,256] and has no region of size [2,1] at offset [39,0].")
	_, err = corpus.GetRows(ctx, "plain", 0, 1)
	errorIs(t, err, "Property `plain` is Tensor<Int32>[4] and has no rows.")

	// Loading gives the ragged value.
	loaded, err := corpus.LoadValue(ctx, "large", nil)
	must(t, err)
	offsets, values = floatRowsOf(t, loaded)
	if !reflect.DeepEqual(offsets, []uint32{0, 10, 10, 30, 40}) || !reflect.DeepEqual(values, countingFloats(0, 40*256)) {
		t.Fatalf("loaded %v and %d elements", offsets, len(values))
	}

	// Ragged arguments and results: inline, leased each way, and returned to their owner.
	x := corpusRows(5, 2, 0, 3)
	echoed, err := corpus.Invoke(ctx, "echo", x)
	must(t, err)
	if rows := raggedRows(t, echoed); !reflect.DeepEqual(rows, [][]int32{{5, 6}, {}, {7, 8, 9}}) {
		t.Fatalf("echo %v", rows)
	}
	c.SetInlineTensorLimit(1)
	count, err := corpus.Invoke(ctx, "count", x)
	must(t, err)
	if !numberIs(count, 3) {
		t.Fatalf("count %v", count)
	}
	kept, err := corpus.Invoke(ctx, "keep", x)
	must(t, err)
	if kept != any(x) {
		t.Fatalf("keep answered %v; want this client's own ragged value", kept)
	}
	c.SetInlineTensorLimit(0)
	made, err := corpus.Invoke(ctx, "make", int32(4))
	must(t, err)
	offsets, values = floatRowsOf(t, made)
	if !reflect.DeepEqual(offsets, []uint32{0, 0, 10, 30, 30}) || !reflect.DeepEqual(values, countingFloats(0, 30*256)) {
		t.Fatalf("make gave %v and %d elements", offsets, len(values))
	}
	eventually(t, func() bool { return c.leases.ownedCount() == 0 && c.leases.heldCount() == 0 })
}

func TestAnEsiurTsClientUsesTheRaggedTensorsOfAGoNode(t *testing.T) {
	tsRoot(t)
	// sys/large-corpus has 8000 bytes of values, above the node's inline limit: a head.
	node, corpus := hostCorpus(t, ServerConfig{InlineTensorLimit: 4096}, 3, 1)
	large := make([]int, 40)
	for i := range large {
		large[i] = 50
	}
	must(t, node.warehouse.Put(timeout(t), "sys/large-corpus", newCorpus(large...)))
	client := runTsClient(t, portOf(node.ws), map[string]any{"ragged": true})
	report := client.next(t)
	if report["phase"] != "ragged" || report["error"] != nil {
		t.Fatalf("client reported %v", report)
	}
	check := func(key string, want any) {
		t.Helper()
		if fmt.Sprint(report[key]) != fmt.Sprint(want) {
			t.Errorf("%s = %v, want %v", key, report[key], want)
		}
	}
	check("declared", "Ragged<Int32>[*,~]")
	check("tokens", [][]int{{0, 1, 2}, {3}})
	check("afterRegion", [][]int{{0, 10, 20}, {3}})
	check("echo", [][]int{{5, 6}, {}, {7, 8, 9}})
	check("count", 3)
	check("keep", true)
	check("setRows", "true")
	check("badRows", "Item [0] has 2 entries where the offsets of `tokens` give 3; SetRows keeps the row lengths.")
	check("head", "Ragged<Int32>[40,~]")
	check("rows", [][]int{countingInts(100, 50), countingInts(150, 50)})
	check("loadedRows", 40)
	if got := raggedRows(t, corpus.Tokens.Get()); !reflect.DeepEqual(got, [][]int32{{0, 10, 20}, {-1}}) {
		t.Fatalf("the node has %v", got)
	}
	fmt.Fprintln(client.stdin, "go")
}

func countingInts(from, count int) []int {
	out := make([]int, count)
	for i := range out {
		out[i] = from + i
	}
	return out
}
