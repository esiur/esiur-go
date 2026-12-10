package ep

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/resource"
)

// A model served behind a batcher (esiur-dotnet docs/serving.md), called by a Go client: TypeScript
// and Go nodes do not serve, they call a served function, read its status resource and tell Busy
// (52). Two nodes serve here, each hosting the model as sys/serving and its ServingStatus as
// sys/serving/status:
//
//   - esiur-dotnet, the InteropServer of esiur-ts (interop/ServingProbe.cs), when
//     ESIUR_DOTNET_INTEROP holds the path of its InteropServer.dll (see dotnet_interop_test.go);
//   - esiur-python, tools/serving_node.py of an esiur-python checkout, over TCP, when
//     ESIUR_PYTHON_SERVING holds the Python interpreter and the path of that script, separated as
//     in PATH (";" on Windows):
//     ESIUR_PYTHON_SERVING=C:\esiur-python\.venv\Scripts\python.exe;C:\esiur-python\tools\serving_node.py
//
// Both are skipped when their variable is unset. Each test starts its own node.

func TestBusyIsCode52(t *testing.T) {
	if core.Busy != 52 || core.Busy.String() != "Busy" || core.Cancelled != 51 {
		t.Fatalf("Busy is %d (%s), Cancelled %d", core.Busy, core.Busy, core.Cancelled)
	}
	if got := core.ExceptionCode(53).String(); got != "ExceptionCode(53)" {
		t.Fatalf("an unknown code reads %q", got)
	}
}

// servingStatusMembers are the properties of a ServingStatus and their types (docs/serving.md,
// "Status").
var servingStatusMembers = map[string]string{
	"queueDepth": "Int32", "queueLimit": "Int32", "running": "Int32",
	"completed": "UInt64", "failed": "UInt64", "refused": "UInt64", "cancelled": "UInt64",
	"latencyP50": "Float64", "latencyP95": "Float64", "latencyP99": "Float64", "batchSize": "Float64",
}

// queueFull is the refusal of a call to a full queue of 2.
const queueFull = "The queue is full: 2 calls are waiting."

// servedModel is a connection to a node that serves a model, and the model and its status attached.
type servedModel struct {
	t      *testing.T
	c      *Connection
	model  *RemoteResource
	status *RemoteResource
}

func attachServed(t *testing.T, endpoint string) *servedModel {
	t.Helper()
	c, err := Connect(within(t, 60*time.Second), endpoint, Config{})
	must(t, err)
	t.Cleanup(c.Close)
	model, err := c.Get(timeout(t), "sys/serving")
	must(t, err)
	status, err := c.Get(timeout(t), "sys/serving/status")
	must(t, err)
	return &servedModel{t: t, c: c, model: model, status: status}
}

// call invokes a function of the model under ctx.
func (s *servedModel) call(ctx context.Context, name string, args ...any) (any, error) {
	return s.model.Invoke(ctx, memberOf(s.t, s.model, name), args...)
}

// must invokes a function of the model that has to succeed.
func (s *servedModel) must(name string, args ...any) any {
	s.t.Helper()
	v, err := s.call(timeout(s.t), name, args...)
	must(s.t, err)
	return v
}

// number reads a status property as this client's copy has it now, whatever type it travelled
// as: a Float64 may come narrowed to an integer, a UInt64 to a smaller one.
func (s *servedModel) number(name string) float64 {
	s.t.Helper()
	v, err := s.status.Get(memberOf(s.t, s.status, name))
	must(s.t, err)
	n, ok := numberOf(v)
	if !ok {
		s.t.Fatalf("the status' %s is %v (%T)", name, v, v)
	}
	return n
}

// until waits for a status property to pass test, told by its changes rather than by polling.
func (s *servedModel) until(name string, test func(float64) bool) float64 {
	s.t.Helper()
	changed := make(chan struct{}, 1)
	remove, err := s.status.OnProperty(memberOf(s.t, s.status, name), func(any) {
		select {
		case changed <- struct{}{}:
		default:
		}
	})
	must(s.t, err)
	defer remove()
	limit := time.After(5 * time.Second)
	for {
		if v := s.number(name); test(v) {
			return v
		}
		select {
		case <-changed:
		case <-limit:
			s.t.Fatalf("the status' %s stayed %v", name, s.number(name))
		}
	}
}

func is(want float64) func(float64) bool { return func(v float64) bool { return v == want } }

// numberOf is any number as a float64.
func numberOf(v any) (float64, bool) {
	r := reflect.ValueOf(v)
	switch r.Kind() {
	case reflect.Float32, reflect.Float64:
		return r.Float(), true
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return float64(r.Int()), true
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return float64(r.Uint()), true
	}
	return 0, false
}

// servingRows is count rows of four Float32, every element value.
func servingRows(count int, value float32) *data.Tensor[float32] {
	elements := make([]float32, count*4)
	for i := range elements {
		elements[i] = value
	}
	return data.MustTensor([]int{count, 4}, elements)
}

// rowsOf reads a result of shape [n, columns] as its rows.
func rowsOf(t *testing.T, value any, columns int) [][]float32 {
	t.Helper()
	tensor := data.AsTensor(value)
	elements, ok := data.TensorData[float32](value)
	if tensor == nil || !ok {
		t.Fatalf("the result is %v (%T), no tensor of Float32", value, value)
	}
	sizes := tensor.Type().Sizes
	if len(sizes) != 2 || sizes[1] != columns {
		t.Fatalf("the result is %s", tensor)
	}
	out := make([][]float32, sizes[0])
	for row := range out {
		out[row] = elements[row*columns : (row+1)*columns]
	}
	return out
}

func sameRows(t *testing.T, what string, got, want [][]float32) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s: %v, want %v", what, got, want)
	}
}

// expectStatusType checks the definition of the status: the members of docs/serving.md, all
// read-only, with their types.
func expectStatusType(t *testing.T, status *RemoteResource) {
	t.Helper()
	def := status.TypeDef()
	if name := def.Name(); name != "ServingStatus" && !strings.HasSuffix(name, ".ServingStatus") {
		t.Errorf("the status is a %s", name)
	}
	if len(def.Properties) != len(servingStatusMembers) {
		names := []string{}
		for _, p := range def.Properties {
			names = append(names, p.Name)
		}
		t.Errorf("the status has the properties %v", names)
	}
	for name, kind := range servingStatusMembers {
		p, err := def.FindProperty(name)
		if err != nil || p == nil {
			t.Errorf("the status has no property %s", name)
			continue
		}
		if p.Name != name {
			t.Errorf("the property %s is named %s", name, p.Name)
		}
		if got := p.ValueType.String(); got != kind {
			t.Errorf("%s is a %s, not a %s", name, got, kind)
		}
		if !resource.IsReadOnly(p) {
			t.Errorf("%s is not read-only", name)
		}
	}
}

// expectWriteRefused checks that the status refuses a write: this client refuses it before it is
// sent, and the node when it is sent anyway. It returns the node's refusal.
func expectWriteRefused(s *servedModel) *core.Error {
	t := s.t
	t.Helper()
	name := memberOf(t, s.status, "queueLimit")
	expectError(t, s.status.Set(timeout(t), name, int32(5)), core.Management, core.ReadOnlyProperty, "")
	p, err := s.status.TypeDef().FindProperty(name)
	must(t, err)
	err = s.c.SetProperty(timeout(t), s.status.InstanceID(), p.Index, int32(5))
	var refusal *core.Error
	if !errors.As(err, &refusal) {
		t.Fatalf("the node answered a write with %v", err)
	}
	if s.number("queueLimit") != 2 {
		t.Fatalf("queueLimit is %v after a refused write", s.number("queueLimit"))
	}
	return refusal
}

// ---- esiur-dotnet --------------------------------------------------------------------------

// dotnetServed attaches sys/serving of a new esiur-dotnet node. ServingProbe takes 4 rows a
// batch and lets 2 calls wait. Classify, ClassifyHigh and ClassifyLow answer each row with its
// sum and the rows of its batch; Hold(ms) holds every batch until Release, or for ms; Started is
// the batches the model started.
func dotnetServed(t *testing.T) *servedModel {
	t.Helper()
	s := attachServed(t, startDotnetNode(t))
	// Whatever a test leaves, the model is let go before the connection closes.
	t.Cleanup(func() { s.model.Invoke(within(t, 5*time.Second), memberOf(t, s.model, "Release")) })
	return s
}

func (s *servedModel) started() int64 {
	s.t.Helper()
	n, ok := data.ToInt64(s.must("Started"))
	if !ok {
		s.t.Fatal("Started answered no number")
	}
	return n
}

// holdDotnet holds the model and runs one call of a row of ones, which the free model takes at
// once and holds. It returns that call.
func (s *servedModel) holdDotnet() *settled[any] {
	s.t.Helper()
	before := s.started()
	s.must("Hold", int32(10_000))
	running := async(func() (any, error) { return s.call(untimed(s.t), "Classify", servingRows(1, 1)) })
	eventually(s.t, func() bool { return s.started() == before+1 })
	return running
}

// classified is the answer of a call to Classify: one row [sum, rows of the batch] per row.
func (s *servedModel) classified(call *settled[any]) [][]float32 {
	s.t.Helper()
	v, err := call.wait(s.t)
	must(s.t, err)
	return rowsOf(s.t, v, 2)
}

func TestGoClientCallsTheServedModelOfAnEsiurDotnetNode(t *testing.T) {
	s := dotnetServed(t)
	expectStatusType(t, s.status)
	if s.number("queueLimit") != 2 {
		t.Fatalf("queueLimit is %v", s.number("queueLimit"))
	}
	completed, before := s.number("completed"), s.started()

	// A call to a free model runs at once, alone.
	v, err := s.call(timeout(t), "Classify", servingRows(1, 0.5))
	must(t, err)
	sameRows(t, "a call alone", rowsOf(t, v, 2), [][]float32{{2, 1}})

	// Calls that wait together run as one batch: three rows.
	running := s.holdDotnet()
	second := async(func() (any, error) { return s.call(untimed(t), "Classify", servingRows(1, 2)) })
	third := async(func() (any, error) { return s.call(untimed(t), "Classify", servingRows(2, 3)) })
	s.until("queueDepth", is(2))
	s.must("Release")
	sameRows(t, "the call that ran first", s.classified(running), [][]float32{{4, 1}})
	sameRows(t, "the second", s.classified(second), [][]float32{{8, 3}})
	sameRows(t, "the third", s.classified(third), [][]float32{{12, 3}, {12, 3}})
	if got := s.started(); got != before+3 {
		t.Fatalf("%d batches started, not 3", got-before)
	}
	s.until("completed", is(completed+4))
	s.until("batchSize", func(v float64) bool { return v > 0 })
	s.until("queueDepth", is(0))
	s.until("running", is(0))
}

func TestGoClientIsToldBusyByAnEsiurDotnetNode(t *testing.T) {
	s := dotnetServed(t)
	refused, before := s.number("refused"), s.started()

	// A full queue: one call runs, two wait, and the next is refused.
	running := s.holdDotnet()
	waiting := []*settled[any]{
		async(func() (any, error) { return s.call(untimed(t), "Classify", servingRows(1, 2)) }),
		async(func() (any, error) { return s.call(untimed(t), "Classify", servingRows(1, 3)) }),
	}
	s.until("queueDepth", is(2))
	_, err := s.call(timeout(t), "Classify", servingRows(1, 4))
	var e *core.Error
	if !errors.As(err, &e) || e.Code != core.Busy {
		t.Fatalf("a call to a full queue failed with %v", err)
	}
	expectError(t, err, core.Exception, core.Busy, queueFull)
	s.until("refused", is(refused+1))
	s.must("Release")
	sameRows(t, "the call that ran", s.classified(running), [][]float32{{4, 1}})
	sameRows(t, "the first that waited", s.classified(waiting[0]), [][]float32{{8, 2}})
	sameRows(t, "the second that waited", s.classified(waiting[1]), [][]float32{{12, 2}})

	// A call of a higher priority takes the place of the newest waiting one of a lower.
	running = s.holdDotnet()
	older := async(func() (any, error) { return s.call(untimed(t), "ClassifyLow", servingRows(1, 2)) })
	s.until("queueDepth", is(1))
	newer := async(func() (any, error) { return s.call(untimed(t), "ClassifyLow", servingRows(1, 3)) })
	s.until("queueDepth", is(2))
	_, err = s.call(timeout(t), "ClassifyLow", servingRows(1, 4))
	expectError(t, err, core.Exception, core.Busy, queueFull)
	high := async(func() (any, error) { return s.call(untimed(t), "ClassifyHigh", servingRows(1, 5)) })
	_, err = newer.wait(t)
	expectError(t, err, core.Exception, core.Busy, queueFull)
	s.until("refused", is(refused+3))
	s.must("Release")
	sameRows(t, "the call that ran", s.classified(running), [][]float32{{4, 1}})
	sameRows(t, "the call of High", s.classified(high), [][]float32{{20, 2}})
	sameRows(t, "the older of Low", s.classified(older), [][]float32{{8, 2}})
	if got := s.started(); got != before+4 {
		t.Fatalf("%d batches started, not 4", got-before)
	}
	s.until("queueDepth", is(0))
	s.until("running", is(0))
}

func TestGoClientCallsThatEndWhileTheyWaitNeverReachTheModelOfAnEsiurDotnetNode(t *testing.T) {
	s := dotnetServed(t)
	cancelled, before := s.number("cancelled"), s.started()

	// A deadline that passes while the call waits.
	running := s.holdDotnet()
	late := async(func() (any, error) { return s.call(within(t, time.Second), "Classify", servingRows(1, 2)) })
	s.until("queueDepth", is(1))
	if _, err := late.wait(t); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("a call past its deadline failed with %v", err)
	}
	s.until("cancelled", is(cancelled+1))
	s.until("queueDepth", is(0))
	s.must("Release")
	sameRows(t, "the call that ran", s.classified(running), [][]float32{{4, 1}})
	if got := s.started(); got != before+1 {
		t.Fatalf("%d batches started, not 1", got-before)
	}

	// A caller that cancels while its call waits.
	running = s.holdDotnet()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	given := async(func() (any, error) { return s.call(ctx, "Classify", servingRows(1, 2)) })
	s.until("queueDepth", is(1))
	kept := async(func() (any, error) { return s.call(untimed(t), "Classify", servingRows(1, 3)) })
	s.until("queueDepth", is(2))
	cancel()
	if _, err := given.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("a cancelled call failed with %v", err)
	}
	s.until("cancelled", is(cancelled+2))
	s.until("queueDepth", is(1))
	s.must("Release")
	sameRows(t, "the call that ran", s.classified(running), [][]float32{{4, 1}})
	// The call that was kept ran alone: the cancelled one never reached the model.
	sameRows(t, "the call that was kept", s.classified(kept), [][]float32{{12, 1}})
	if got := s.started(); got != before+3 {
		t.Fatalf("%d batches started, not 3", got-before)
	}
	s.until("queueDepth", is(0))
	s.until("running", is(0))
}

func TestGoClientCannotWriteTheServingStatusOfAnEsiurDotnetNode(t *testing.T) {
	s := dotnetServed(t)
	refusal := expectWriteRefused(s)
	t.Logf("the esiur-dotnet node refused a write with %v %v %q", refusal.Type, refusal.Code, refusal.Message)
}

// ---- esiur-python --------------------------------------------------------------------------

// startPythonServing starts tools/serving_node.py with the options given, and returns its TCP
// endpoint. Its sys/serving doubles each element of rows of four (infer), and has hold, release,
// state ([waiting, running, batches started], not throttled as the status is), batches (the rows
// of each batch started), fail(code, message) and stop.
func startPythonServing(t *testing.T, options map[string]any) string {
	t.Helper()
	setting := os.Getenv("ESIUR_PYTHON_SERVING")
	if setting == "" {
		t.Skip("needs a Python interpreter and esiur-python's tools/serving_node.py (ESIUR_PYTHON_SERVING)")
	}
	parts := filepath.SplitList(setting)
	if len(parts) != 2 {
		t.Fatalf("ESIUR_PYTHON_SERVING holds %q: the interpreter and the script, separated by %q", setting, string(os.PathListSeparator))
	}
	python, script := parts[0], parts[1]
	for _, path := range parts {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("ESIUR_PYTHON_SERVING: %v", err)
		}
	}
	encoded, err := json.Marshal(options)
	must(t, err)
	cmd := exec.Command(python, script, string(encoded))
	cmd.Dir = filepath.Dir(filepath.Dir(script))
	stdout, err := cmd.StdoutPipe()
	must(t, err)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	must(t, cmd.Start())
	t.Cleanup(func() {
		// The python.exe of a virtual environment on Windows runs the interpreter as its child:
		// end the whole tree.
		if runtime.GOOS == "windows" {
			exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid)).Run()
		}
		cmd.Process.Kill()
		cmd.Wait()
		if t.Failed() && stderr.Len() > 0 {
			t.Logf("python stderr:\n%s", stderr.String())
		}
	})

	ready := make(chan int, 1)
	go func() {
		scanner := bufio.NewScanner(stdout)
		told := false
		for scanner.Scan() {
			var line struct {
				Phase string `json:"phase"`
				TCP   int    `json:"tcp"`
			}
			if !told && json.Unmarshal(scanner.Bytes(), &line) == nil && line.Phase == "ready" {
				told = true
				ready <- line.TCP
			}
		}
		if !told {
			ready <- 0
		}
	}()
	select {
	case port := <-ready:
		if port == 0 {
			t.Fatalf("the esiur-python node ended before it was ready:\n%s", stderr.String())
		}
		return fmt.Sprintf("tcp://127.0.0.1:%d", port)
	case <-time.After(60 * time.Second):
		t.Fatal("timed out waiting for the esiur-python node")
	}
	return ""
}

func pythonServed(t *testing.T) *servedModel {
	t.Helper()
	endpoint := startPythonServing(t, map[string]any{
		"ws": 0, "tcp": 0, "queueLimit": 2, "maximumBatchSize": 8, "statusInterval": 0.5, "maximumDelay": 0,
	})
	s := attachServed(t, endpoint)
	t.Cleanup(func() { s.model.Invoke(within(t, 5*time.Second), memberOf(t, s.model, "release")) })
	return s
}

// state is [waiting, running, batches started] of the Python model, now.
func (s *servedModel) state() [3]int64 {
	s.t.Helper()
	var out [3]int64
	list := reflect.ValueOf(s.must("state"))
	if list.Kind() != reflect.Slice || list.Len() != 3 {
		s.t.Fatalf("state answered %v", list)
	}
	for i := range out {
		n, ok := data.ToInt64(list.Index(i).Interface())
		if !ok {
			s.t.Fatalf("state answered %v", list)
		}
		out[i] = n
	}
	return out
}

// batches is the rows of each batch the Python model started.
func (s *servedModel) batches() []int64 {
	s.t.Helper()
	var out []int64
	list := reflect.ValueOf(s.must("batches"))
	if list.Kind() != reflect.Slice {
		s.t.Fatalf("batches answered %v", list)
	}
	for i := range list.Len() {
		n, ok := data.ToInt64(list.Index(i).Interface())
		if !ok {
			s.t.Fatalf("batches answered %v", list)
		}
		out = append(out, n)
	}
	return out
}

// holdPython holds the model and runs one call of a row of ones, which the free model takes at
// once and holds. It returns that call.
func (s *servedModel) holdPython() *settled[any] {
	s.t.Helper()
	before := s.state()[2]
	s.must("hold")
	running := async(func() (any, error) { return s.call(untimed(s.t), "infer", servingRows(1, 1)) })
	eventually(s.t, func() bool { st := s.state(); return st[1] == 1 && st[2] == before+1 })
	return running
}

// doubled is the answer of a call to infer: its rows, each element doubled.
func (s *servedModel) doubled(call *settled[any]) [][]float32 {
	s.t.Helper()
	v, err := call.wait(s.t)
	must(s.t, err)
	return rowsOf(s.t, v, 4)
}

func rowsFilled(count int, value float32) [][]float32 {
	out := make([][]float32, count)
	for i := range out {
		out[i] = []float32{value, value, value, value}
	}
	return out
}

func TestGoClientCallsTheServedModelOfAnEsiurPythonNode(t *testing.T) {
	s := pythonServed(t)
	expectStatusType(t, s.status)
	if s.number("queueLimit") != 2 {
		t.Fatalf("queueLimit is %v", s.number("queueLimit"))
	}
	// Before the first call the latencies are 0, whatever number type they travel as.
	for _, name := range []string{"latencyP50", "latencyP95", "latencyP99", "batchSize", "completed"} {
		if v := s.number(name); v != 0 {
			t.Fatalf("%s is %v before the first call", name, v)
		}
	}

	// A call to a free model runs at once, alone.
	v, err := s.call(timeout(t), "infer", servingRows(1, 0.5))
	must(t, err)
	sameRows(t, "a call alone", rowsOf(t, v, 4), rowsFilled(1, 1))

	// Calls that wait together run as one batch: three rows.
	running := s.holdPython()
	second := async(func() (any, error) { return s.call(untimed(t), "infer", servingRows(1, 2)) })
	third := async(func() (any, error) { return s.call(untimed(t), "infer", servingRows(2, 3)) })
	eventually(t, func() bool { return s.state()[0] == 2 })
	s.until("queueDepth", is(2))
	s.must("release")
	sameRows(t, "the call that ran first", s.doubled(running), rowsFilled(1, 2))
	sameRows(t, "the second", s.doubled(second), rowsFilled(1, 4))
	sameRows(t, "the third", s.doubled(third), rowsFilled(2, 6))
	if got := s.batches(); !reflect.DeepEqual(got, []int64{1, 1, 3}) {
		t.Fatalf("the batches had %v rows", got)
	}
	s.until("completed", is(4))
	s.until("batchSize", func(v float64) bool { return v > 0 })
	s.until("latencyP50", func(v float64) bool { return v > 0 })
	s.until("queueDepth", is(0))
	s.until("running", is(0))

	// A Busy raised by a function keeps its code and its message.
	_, err = s.call(timeout(t), "fail", int32(core.Busy), "Try elsewhere.")
	expectError(t, err, core.Exception, core.Busy, "Try elsewhere.")
}

func TestGoClientIsToldBusyByAnEsiurPythonNode(t *testing.T) {
	s := pythonServed(t)

	// A full queue: one call runs, two wait, and the next is refused.
	running := s.holdPython()
	waiting := []*settled[any]{
		async(func() (any, error) { return s.call(untimed(t), "infer", servingRows(1, 2)) }),
		async(func() (any, error) { return s.call(untimed(t), "infer", servingRows(1, 3)) }),
	}
	eventually(t, func() bool { return s.state()[0] == 2 })
	_, err := s.call(timeout(t), "infer", servingRows(1, 4))
	var e *core.Error
	if !errors.As(err, &e) || e.Code != core.Busy {
		t.Fatalf("a call to a full queue failed with %v", err)
	}
	expectError(t, err, core.Exception, core.Busy, queueFull)
	s.until("refused", is(1))
	s.must("release")
	sameRows(t, "the call that ran", s.doubled(running), rowsFilled(1, 2))
	sameRows(t, "the first that waited", s.doubled(waiting[0]), rowsFilled(1, 4))
	sameRows(t, "the second that waited", s.doubled(waiting[1]), rowsFilled(1, 6))
	if got := s.batches(); !reflect.DeepEqual(got, []int64{1, 2}) {
		t.Fatalf("the batches had %v rows", got)
	}
	s.until("completed", is(3))

	// A node that stops refuses every later call. Its status is not set any more once it has
	// stopped (docs/serving.md, "Status"), so the refusal is not counted where a client sees it.
	s.must("stop")
	for i := range 2 {
		_, err = s.call(timeout(t), "infer", servingRows(1, float32(5+i)))
		expectError(t, err, core.Exception, core.Busy, "The service is stopping.")
	}
}

func TestGoClientCallsThatEndWhileTheyWaitNeverReachTheModelOfAnEsiurPythonNode(t *testing.T) {
	s := pythonServed(t)

	// A deadline that passes while the call waits.
	running := s.holdPython()
	late := async(func() (any, error) { return s.call(within(t, time.Second), "infer", servingRows(1, 2)) })
	eventually(t, func() bool { return s.state()[0] == 1 })
	if _, err := late.wait(t); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("a call past its deadline failed with %v", err)
	}
	s.until("cancelled", is(1))
	eventually(t, func() bool { return s.state()[0] == 0 })
	s.must("release")
	sameRows(t, "the call that ran", s.doubled(running), rowsFilled(1, 2))
	if got := s.batches(); !reflect.DeepEqual(got, []int64{1}) {
		t.Fatalf("the batches had %v rows", got)
	}

	// A caller that cancels while its call waits.
	running = s.holdPython()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	given := async(func() (any, error) { return s.call(ctx, "infer", servingRows(1, 2)) })
	eventually(t, func() bool { return s.state()[0] == 1 })
	kept := async(func() (any, error) { return s.call(untimed(t), "infer", servingRows(2, 3)) })
	eventually(t, func() bool { return s.state()[0] == 2 })
	cancel()
	if _, err := given.wait(t); !errors.Is(err, context.Canceled) {
		t.Fatalf("a cancelled call failed with %v", err)
	}
	s.until("cancelled", is(2))
	eventually(t, func() bool { return s.state()[0] == 1 })
	s.must("release")
	sameRows(t, "the call that ran", s.doubled(running), rowsFilled(1, 2))
	sameRows(t, "the call that was kept", s.doubled(kept), rowsFilled(2, 6))
	// The call that was kept ran alone: the cancelled one never reached the model.
	if got := s.batches(); !reflect.DeepEqual(got, []int64{1, 1, 2}) {
		t.Fatalf("the batches had %v rows", got)
	}
	eventually(t, func() bool { st := s.state(); return st[0] == 0 && st[1] == 0 })
}

func TestGoClientCannotWriteTheServingStatusOfAnEsiurPythonNode(t *testing.T) {
	s := pythonServed(t)
	refusal := expectWriteRefused(s)
	t.Logf("the esiur-python node refused a write with %v %v %q", refusal.Type, refusal.Code, refusal.Message)
}
