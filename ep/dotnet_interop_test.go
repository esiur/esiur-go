package ep

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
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

// Tensors beyond one packet and region writes against a real esiur-dotnet peer, in both
// directions. The peer is the InteropServer of esiur-ts (esiur-ts/interop, built with
// `dotnet build -c Release`): these tests run when ESIUR_DOTNET_INTEROP holds the path of its
// InteropServer.dll and `dotnet` is on the PATH, and are skipped otherwise.
//
// As a node it hosts sys/large (interop/LargeTensorProbe.cs): weights, 64 x 256 Float32 with
// element i = i / 2, region writable, and plain, which is not. As a client it runs
// interop/LargeTensorClient.cs against a node that hosts the same.

func dotnetInterop(t *testing.T) string {
	t.Helper()
	dll := os.Getenv("ESIUR_DOTNET_INTEROP")
	if dll == "" {
		t.Skip("needs the InteropServer.dll of esiur-ts/interop (ESIUR_DOTNET_INTEROP)")
	}
	if _, err := os.Stat(dll); err != nil {
		t.Fatalf("ESIUR_DOTNET_INTEROP: %v", err)
	}
	if _, err := exec.LookPath("dotnet"); err != nil {
		t.Skip("needs dotnet")
	}
	return dll
}

// dotnetLargeElements is the tensor sys/large of the esiur-dotnet node starts with.
func dotnetLargeElements() []float32 {
	elements := make([]float32, largeRows*largeColumns)
	for i := range elements {
		elements[i] = float32(i) * 0.5
	}
	return elements
}

// dotnetChecksum is LargeTensorProbe.Checksum over a copy.
func dotnetChecksum(elements []float32) float64 {
	sum := 0.0
	for i, v := range elements {
		sum += float64(v) * float64(i/largeColumns+1)
	}
	return sum
}

// startDotnetNode starts the InteropServer as a node on a free port and returns its endpoint.
func startDotnetNode(t *testing.T) string {
	t.Helper()
	dll := dotnetInterop(t)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	must(t, err)
	port := listener.Addr().(*net.TCPAddr).Port
	listener.Close()

	cmd := exec.Command("dotnet", dll)
	cmd.Env = append(os.Environ(), fmt.Sprintf("ESIUR_INTEROP_PORT=%d", port))
	stdin, err := cmd.StdinPipe()
	must(t, err)
	stdout, err := cmd.StdoutPipe()
	must(t, err)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	must(t, cmd.Start())
	t.Cleanup(func() {
		stdin.Close()
		cmd.Process.Kill()
		cmd.Wait()
		if t.Failed() && stderr.Len() > 0 {
			t.Logf("dotnet stderr:\n%s", stderr.String())
		}
	})

	ready := make(chan bool, 1)
	go func() {
		scanner := bufio.NewScanner(stdout)
		told := false
		for scanner.Scan() {
			if !told && strings.HasPrefix(scanner.Text(), "ESIUR-INTEROP-READY") {
				told = true
				ready <- true
			}
		}
		if !told {
			ready <- false
		}
	}()
	select {
	case ok := <-ready:
		if !ok {
			t.Fatalf("the esiur-dotnet node ended before it was ready:\n%s", stderr.String())
		}
	case <-time.After(60 * time.Second):
		t.Fatal("timed out waiting for the esiur-dotnet node")
	}
	return fmt.Sprintf("ws://127.0.0.1:%d", port)
}

// memberOf finds a member of the peer's type whatever the case of its first letter.
func memberOf(t *testing.T, r *RemoteResource, name string) string {
	t.Helper()
	def := r.TypeDef()
	for _, candidate := range []string{name, strings.ToUpper(name[:1]) + name[1:], strings.ToLower(name[:1]) + name[1:]} {
		if _, err := def.FindProperty(candidate); err == nil {
			return candidate
		}
		if _, err := def.FindFunction(candidate); err == nil {
			return candidate
		}
	}
	t.Fatalf("the peer's type has no member %s", name)
	return ""
}

// float32s reads a list of Float32 however the peer typed it.
func float32s(t *testing.T, value any) []float32 {
	t.Helper()
	switch v := value.(type) {
	case []float32:
		return v
	case []any:
		out := make([]float32, len(v))
		for i, item := range v {
			f, ok := item.(float32)
			if !ok {
				t.Fatalf("item %d is %T", i, item)
			}
			out[i] = f
		}
		return out
	}
	if elements, ok := data.TensorData[float32](value); ok {
		return elements
	}
	t.Fatalf("%T is no list of Float32", value)
	return nil
}

func TestGoClientUsesTheLargeTensorOfAnEsiurDotnetNode(t *testing.T) {
	endpoint := startDotnetNode(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	c, err := Connect(ctx, endpoint, smallClient(0))
	must(t, err)
	defer c.Close()
	large, err := c.Get(ctx, "sys/large")
	must(t, err)
	weights, plain := memberOf(t, large, "weights"), memberOf(t, large, "plain")
	reset, fillRows, rowOf, checksum := memberOf(t, large, "Reset"), memberOf(t, large, "FillRows"), memberOf(t, large, "Row"), memberOf(t, large, "Checksum")
	invoke := func(name string, args ...any) any {
		t.Helper()
		value, err := large.Invoke(ctx, name, args...)
		must(t, err)
		return value
	}
	nodeRow := func(row int) []float32 {
		t.Helper()
		return float32s(t, invoke(rowOf, int32(row)))
	}
	nodeChecksum := func() float64 {
		t.Helper()
		// esiur-dotnet sends a Float64 in the smallest type that holds it exactly.
		value := reflect.ValueOf(invoke(checksum))
		switch {
		case value.CanFloat():
			return value.Float()
		case value.CanInt():
			return float64(value.Int())
		case value.CanUint():
			return float64(value.Uint())
		}
		t.Fatalf("Checksum is %v, no number", value)
		return 0
	}
	// inStepWithNode waits until the copy is the node's tensor, by the checksum and by rows.
	inStepWithNode := func(want []float32, rows ...int) {
		t.Helper()
		sum := nodeChecksum()
		if sum != dotnetChecksum(want) {
			t.Fatalf("the node's checksum is %v, and %v is expected", sum, dotnetChecksum(want))
		}
		deadline := time.Now().Add(10 * time.Second)
		for large.TensorState(weights) != TensorLoaded || dotnetChecksum(weightsOfProperty(t, large, weights)) != sum {
			if time.Now().After(deadline) {
				t.Fatalf("the copy (%s) never became the node's tensor", large.TensorState(weights))
			}
			time.Sleep(5 * time.Millisecond)
		}
		sameFloats(t, "the copy", weightsOfProperty(t, large, weights), want)
		for _, row := range rows {
			sameFloats(t, fmt.Sprintf("the node's row %d", row), nodeRow(row), want[row*largeColumns:(row+1)*largeColumns])
		}
	}

	// A known state, whatever ran before.
	invoke(reset)
	want := dotnetLargeElements()

	// 65536 bytes are above the 16 KiB this client allows: a head, and what fits is there.
	head := large.TensorHead(weights)
	if head == nil || head.String() != "Tensor<Float32>[64,256]" || head.ByteLength() != largeBytes ||
		large.Value(weights) != nil || large.TensorState(weights) != TensorUnloaded {
		t.Fatalf("weights is %v with the head %v (%s)", large.Value(weights), head, large.TensorState(weights))
	}
	if got := data.AsTensor(large.Value(plain)); got == nil || got.String() != "Tensor<Float32>[2,3]" || large.TensorHead(plain) != nil {
		t.Fatalf("plain %v", large.Value(plain))
	}

	// A region of the unloaded tensor.
	rows, err := large.GetRegion(ctx, weights, []int{5, 0}, []int{2, largeColumns})
	must(t, err)
	if got := data.AsTensor(rows).String(); got != "Tensor<Float32>[2,256]" {
		t.Fatalf("the region is %s", got)
	}
	sameFloats(t, "rows 5 and 6", floats(t, rows), want[5*largeColumns:7*largeColumns])
	if large.TensorState(weights) != TensorUnloaded {
		t.Fatal("reading a region loaded the tensor")
	}
	// A region the reply cannot carry to this client is refused by the node.
	_, err = large.GetRegion(ctx, weights, []int{0, 0}, []int{largeRows, largeColumns})
	if code, message := messageOf(t, err); code != core.ParserLimitExceeded {
		t.Fatalf("a region above the client's allocation limit: %s %q", code, message)
	}

	// The whole tensor, in chunks of the 16 KiB this client allows: element i is i / 2.
	var mu sync.Mutex
	var progress [][2]int64
	loaded, err := large.LoadTensor(ctx, weights, func(done, total int64) {
		mu.Lock()
		progress = append(progress, [2]int64{done, total})
		mu.Unlock()
	})
	must(t, err)
	sameFloats(t, "the tensor loaded", floats(t, loaded), want)
	if large.Value(weights) != any(loaded) || large.TensorHead(weights) != nil {
		t.Fatal("the tensor loaded is not the one the property holds")
	}
	eventually(t, func() bool { mu.Lock(); defer mu.Unlock(); return len(progress) == 4 })
	mu.Lock()
	if last := progress[len(progress)-1]; last != [2]int64{largeBytes, largeBytes} {
		t.Fatalf("progress ended at %v", last)
	}
	mu.Unlock()
	inStepWithNode(want, 0, 63)

	// A region write is applied by the node and comes back as a region update.
	var seen changeLog
	remove, err := large.OnPropertyChange(weights, seen.add)
	must(t, err)
	stale := large.Age(weights)
	written := rowCounting(1000)
	revision, err := large.SetRegion(ctx, weights, []int{7, 0}, written)
	must(t, err)
	if revision <= stale {
		t.Fatalf("the write was given revision %d after %d", revision, stale)
	}
	eventually(t, func() bool { return large.Age(weights) == revision })
	changes := seen.get()
	if len(changes) != 1 || changes[0].Region == nil || changes[0].Head != nil || changes[0].Age != revision ||
		!reflect.DeepEqual(changes[0].RegionOffset, []int{7, 0}) || changes[0].Region.Value.String() != "Tensor<Float32>[1,256]" {
		t.Fatalf("the write came back as %+v", changes)
	}
	remove()
	copy(want[7*largeColumns:], written.Data)
	inStepWithNode(want, 7, 6, 8)

	// A conditional write that builds on a revision the property has left is refused, and
	// applied when it builds on the revision the property has.
	eights := rowFilled(8)
	_, err = large.SetRegionAt(ctx, weights, []int{2, 0}, eights, stale)
	code, message := messageOf(t, err)
	if code != core.RevisionConflict || !strings.Contains(message,
		fmt.Sprintf("is at revision %d and the write builds on revision %d.", revision, stale)) {
		t.Fatalf("a write that lost: %s %q", code, message)
	}
	inStepWithNode(want, 2)
	retried, err := large.SetRegionAt(ctx, weights, []int{2, 0}, eights, large.Age(weights))
	must(t, err)
	if retried <= revision {
		t.Fatalf("the retry was given revision %d after %d", retried, revision)
	}
	eventually(t, func() bool { return large.Age(weights) == retried })
	copy(want[2*largeColumns:], eights.Data)
	inStepWithNode(want, 2)

	// A property that is not region writable.
	_, err = large.SetRegion(ctx, plain, []int{0, 0}, data.MustTensor([]int{1, 3}, []float32{1, 2, 3}))
	if code, message := messageOf(t, err); !strings.Contains(message, "does not accept region writes.") {
		t.Fatalf("a write to a property that is not region writable: %s %q", code, message)
	}
	if large.Age(weights) != retried {
		t.Fatal("a refused write changed the tensor")
	}

	// A load while the node changes rows: the copy ends as the node's tensor. Four rows are
	// 4 KiB and come with their elements, twenty are above this client's limit and come as heads.
	type fill struct {
		row, count int
		value      float32
	}
	fills := []fill{{0, 4, 11}, {30, 20, 12}, {60, 4, 13}, {10, 1, 14}, {20, 20, 15}, {2, 3, 16}, {40, 24, 17}, {33, 1, 18}}
	during := 0
	for round := 0; round < 8; round++ {
		must(t, large.UnloadTensor(weights))
		if large.TensorState(weights) != TensorUnloaded {
			t.Fatal("the tensor was not unloaded")
		}
		var done atomic.Int32
		writing := make(chan error, 1)
		go func() {
			for _, f := range fills {
				if _, err := large.Invoke(ctx, fillRows, int32(f.row), int32(f.count), f.value+float32(round)); err != nil {
					writing <- err
					return
				}
				done.Add(1)
			}
			writing <- nil
		}()
		// Odd rounds start the load after the first change, even ones with it.
		if round%2 == 1 {
			for done.Load() == 0 {
				time.Sleep(time.Millisecond)
			}
		}
		before := done.Load()
		_, err = large.LoadTensor(ctx, weights, nil)
		must(t, err)
		during += int(done.Load() - before)
		must(t, <-writing)
		for _, f := range fills {
			for i := f.row * largeColumns; i < (f.row+f.count)*largeColumns; i++ {
				want[i] = f.value + float32(round)
			}
		}
		inStepWithNode(want, 0, 2, 10, 33, 49, 63)
	}
	if during == 0 {
		t.Error("no load was running while the node changed the tensor")
	}
	t.Logf("%d of %d changes were answered while a load was running", during, 8*len(fills))

	// Leave the node as it was found.
	invoke(reset)
}

// weightsOfProperty reads the proxy's copy of a tensor property while no update is applied to it.
func weightsOfProperty(t *testing.T, r *RemoteResource, name string) []float32 {
	t.Helper()
	var out []float32
	must(t, r.View(name, func(value any) {
		if elements, ok := data.TensorData[float32](value); ok {
			out = append([]float32{}, elements...)
		}
	}))
	return out
}

func TestEsiurDotnetClientUsesTheLargeTensorOfAGoServer(t *testing.T) {
	dll := dotnetInterop(t)
	node, large := hostLarge(t, ServerConfig{})
	// What LargeTensorClient.cs expects: element i is i / 2. Nobody is attached yet.
	copy(large.Weights.Get().Data, dotnetLargeElements())
	want, initialAge := large.snapshot()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "dotnet", dll)
	cmd.Env = append(os.Environ(), "ESIUR_INTEROP_CLIENT_ENDPOINT="+node.ws, "ESIUR_INTEROP_CLIENT_MODE=large")
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("the esiur-dotnet client failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}
	lines := map[string]string{}
	for _, line := range strings.Split(strings.ReplaceAll(stdout.String(), "\r", ""), "\n") {
		if strings.HasPrefix(line, "ESIUR-DOTNET-LARGE-") {
			key, rest, _ := strings.Cut(line, " ")
			lines[key] = rest
		}
	}
	check := func(key, want string) {
		t.Helper()
		got, ok := lines["ESIUR-DOTNET-LARGE-"+key]
		if !ok {
			t.Errorf("the client did not print ESIUR-DOTNET-LARGE-%s:\n%s", key, stdout.String())
		} else if got != want {
			t.Errorf("ESIUR-DOTNET-LARGE-%s %q, want %q", key, got, want)
		}
	}
	check("HEAD", fmt.Sprintf("%dx%d %d", largeRows, largeColumns, largeBytes))
	check("REGION-OK", "")
	check("LOADED", fmt.Sprint(largeRows*largeColumns))
	check("WROTE", fmt.Sprint(initialAge+1))
	check("CONFLICT", fmt.Sprintf("Property `weights` is at revision %d and the write builds on revision %d.", initialAge+1, initialAge))
	check("CONDITIONAL", fmt.Sprint(initialAge+2))
	check("REFUSED", "Property `plain` does not accept region writes.")
	if len(lines) != 7 {
		t.Errorf("the client printed %d kinds of lines:\n%s", len(lines), stdout.String())
	}

	// This node holds the two rows the client wrote, and nothing else has changed.
	copy(want[7*largeColumns:], rowFilled(5).Data)
	copy(want[2*largeColumns:], rowFilled(8).Data)
	elements, age := large.snapshot()
	if age != initialAge+2 {
		t.Errorf("the node is at revision %d, want %d", age, initialAge+2)
	}
	sameFloats(t, "the node's tensor", elements, want)
	if got := floats(t, large.Plain.Get()); !reflect.DeepEqual(got, make([]float32, 6)) {
		t.Errorf("a refused write changed plain: %v", got)
	}
}

// Leased arguments and results with esiur-dotnet (docs/tensor-arguments.md), both ways. As a
// node the program hosts sys/lease (interop/LeaseProbe.cs) at its default limits; as a client in
// the "lease" mode it runs interop/LeaseClient.cs, which leases arguments above 1024 bytes,
// against a node that hosts total and ramp at sys/lease and leases results above 1024 bytes.

func TestGoClientLeasesArgumentsAndResultsWithAnEsiurDotnetNode(t *testing.T) {
	endpoint := startDotnetNode(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	c, err := Connect(ctx, endpoint, Config{})
	must(t, err)
	defer c.Close()
	probe, err := c.Get(ctx, "sys/lease")
	must(t, err)
	reads := serveCounting(c)
	invoke := func(name string, args ...any) any {
		t.Helper()
		value, err := probe.Invoke(ctx, memberOf(t, probe, name), args...)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return value
	}
	calls := invoke("Calls")

	// An 8 MiB argument, above the allocation limit of the node, which reads it.
	x := counting(2048, 1024)
	if v := invoke("Total", x); !numberIs(v, triangle(2048*1024)) {
		t.Fatalf("Total answered %v", v)
	}
	if reads.count.Load() == 0 {
		t.Fatal("the node read nothing of the leased argument")
	}
	// Runs of one type: the second leased between two inline tensors.
	small := counting(2, 2)
	if v := invoke("Three", small, x, small); !numberIs(v, 6+1000*triangle(2048*1024)+6_000_000) {
		t.Fatalf("Three answered %v", v)
	}

	// A 16 MiB result the node leases, loaded by this client.
	sameTensor(t, "the result", invoke("Ramp", int32(4096), int32(1024)), counting(4096, 1024))

	// A TensorLease parameter of the node reads one region of a leased argument.
	c.SetInlineTensorLimit(1024)
	before := reads.count.Load()
	if v := invoke("Corner", counting(64, 64)); !numberIs(v, 65+66) {
		t.Fatalf("Corner answered %v", v)
	}
	if reads.count.Load() != before+1 {
		t.Fatalf("the node read %d regions", reads.count.Load()-before)
	}

	// The handle API: a region read, then the handle returned to the node, which reads nothing.
	v, err := probe.InvokeLeased(ctx, memberOf(t, probe, "Ramp"), int32(4096), int32(1024))
	must(t, err)
	handle, ok := v.(*TensorLease[float32])
	if !ok || handle.Head().String() != "Tensor<Float32>[4096,1024]" {
		t.Fatalf("the handle API answered %#v", v)
	}
	region, err := handle.Region(ctx, []int{1, 1}, []int{1, 2})
	if err != nil || !reflect.DeepEqual(region.Data, []float32{1025, 1026}) {
		t.Fatalf("the region is %v (%v)", region, err)
	}
	if v := invoke("Total", handle); !numberIs(v, triangle(4096*1024)) {
		t.Fatalf("Total of a handle returned to its owner answered %v", v)
	}
	if handle.IsLoaded() || handle.IsEnded() {
		t.Fatal("a handle returned to its owner was loaded or ended")
	}
	handle.Release()

	// An argument above the declared maximum is refused before the function runs.
	_, err = probe.Invoke(ctx, memberOf(t, probe, "Bounded"), counting(32, 32))
	expectError(t, err, core.Management, core.ParserLimitExceeded, "")
	if !strings.Contains(err.Error(), "is declared at most 1024 bytes and cannot hold Tensor<Float32>[32,32] (4096 bytes).") {
		t.Fatalf("the refusal says %q", err.Error())
	}
	if after := invoke("Calls"); !numberIs(after, float64(reflect.ValueOf(calls).Convert(reflect.TypeOf(int64(0))).Int())+6) {
		t.Fatalf("Calls is %v after 6 calls from %v", after, calls)
	}
	noLeasesLeft(t, c)
}

// DotnetLease is what interop/LeaseClient.cs calls at sys/lease.
type DotnetLease struct {
	resource.Base
}

func (*DotnetLease) Total(x *data.Tensor[float32]) float64 {
	total := 0.0
	for _, e := range x.Data {
		total += float64(e)
	}
	return total
}

func (*DotnetLease) Ramp(rows, columns int32) *data.Tensor[float32] {
	return counting(int(rows), int(columns))
}

func TestEsiurDotnetClientLeasesArgumentsAndResultsWithAGoNode(t *testing.T) {
	dll := dotnetInterop(t)
	node := host(t, ServerConfig{InlineTensorLimit: 1024})
	must(t, node.warehouse.Put(context.Background(), "sys/lease", &DotnetLease{}))

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "dotnet", dll)
	cmd.Env = append(os.Environ(), "ESIUR_INTEROP_CLIENT_ENDPOINT="+node.ws, "ESIUR_INTEROP_CLIENT_MODE=lease")
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("the esiur-dotnet client failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}
	var printed []string
	for _, line := range strings.Split(strings.ReplaceAll(stdout.String(), "\r", ""), "\n") {
		if strings.HasPrefix(line, "ESIUR-DOTNET-LEASE-") {
			printed = append(printed, line)
		}
	}
	want := []string{"ESIUR-DOTNET-LEASE-ARGUMENT-OK", "ESIUR-DOTNET-LEASE-RESULT-OK", "ESIUR-DOTNET-LEASE-OK"}
	if !reflect.DeepEqual(printed, want) {
		t.Fatalf("the client printed %v, want %v:\n%s", printed, want, stdout.String())
	}
}

// Call deadlines with esiur-dotnet (docs/call-deadline.md), both ways. As a node the program hosts
// sys/deadline (interop/DeadlineProbe.cs); as a client in the "deadline" mode it runs
// interop/DeadlineClient.cs, which skips its stream (Ticks) against a node without one, as a Go
// node is.

func TestGoClientKeepsDeadlinesWithAnEsiurDotnetNode(t *testing.T) {
	endpoint := startDotnetNode(t)
	c, err := Connect(within(t, 60*time.Second), endpoint, Config{})
	must(t, err)
	defer c.Close()
	probe, err := c.Get(timeout(t), "sys/deadline")
	must(t, err)
	number := func(ctx context.Context, name string, args ...any) int64 {
		t.Helper()
		v, err := probe.Invoke(ctx, memberOf(t, probe, name), args...)
		must(t, err)
		n, ok := data.ToInt64(v)
		if !ok {
			t.Fatalf("%s answered %v", name, v)
		}
		return n
	}
	// The counters never go back to 0.
	started, cancelled := number(untimed(t), "Started"), number(untimed(t), "Cancelled")
	counts := func(ran, stopped int64) {
		t.Helper()
		eventually(t, func() bool {
			return number(untimed(t), "Started") == started+ran && number(untimed(t), "Cancelled") == cancelled+stopped
		})
	}

	// In time, with a deadline and without.
	if got := number(within(t, 20*time.Second), "Slow", int32(50)); got != 50 {
		t.Fatalf("a call in time answered %d", got)
	}
	if left := number(within(t, time.Minute), "TimeLeft"); left < 1 || left > 60_000 {
		t.Fatalf("the node had %d ms left of a minute", left)
	}
	if left := number(untimed(t), "TimeLeft"); left != -1 {
		t.Fatalf("the node had %d ms left of no deadline", left)
	}
	counts(1, 0)

	// Past it: the caller gives up, and the node's function is told.
	at := time.Now()
	if _, err := probe.Invoke(within(t, 600*time.Millisecond), memberOf(t, probe, "Slow"), int32(30_000)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("a call past its deadline failed with %v", err)
	}
	if took := time.Since(at); took < 595*time.Millisecond || took > 10*time.Second {
		t.Fatalf("the call failed after %v", took)
	}
	counts(2, 1)

	// The node's own answers, to a caller without a clock.
	slow, err := probe.TypeDef().FindFunction(memberOf(t, probe, "Slow"))
	must(t, err)
	raw := func(deadline uint32) error {
		value, _, err := c.Composer().ComposeCallRequestWithin([]any{probe.InstanceID(), uint16(slow.Index)}, []any{int32(30_000)}, 0, &deadline)
		must(t, err)
		_, err = rawCall(untimed(t), c, packet.InvokeFunction, value)
		return err
	}
	expectError(t, raw(0), core.Management, core.DeadlineExceeded, "The deadline of 0 ms passed.")
	expectError(t, raw(250), core.Management, core.DeadlineExceeded, "The deadline of 250 ms passed.")
	counts(3, 2)
}

// DotnetDeadline is what interop/DeadlineClient.cs calls at sys/deadline, but for its stream.
type DotnetDeadline struct {
	resource.Base
	started, cancelled atomic.Int32
}

func (d *DotnetDeadline) Slow(ctx context.Context, milliseconds int32) int32 {
	d.started.Add(1)
	select {
	case <-time.After(time.Duration(milliseconds) * time.Millisecond):
	case <-ctx.Done():
		d.cancelled.Add(1)
	}
	return milliseconds
}

func (d *DotnetDeadline) TimeLeft(ctx context.Context) int32 {
	at, ok := ctx.Deadline()
	if !ok {
		return -1
	}
	return int32((time.Until(at) + time.Millisecond - 1) / time.Millisecond)
}

func (d *DotnetDeadline) Started() int32   { return d.started.Load() }
func (d *DotnetDeadline) Cancelled() int32 { return d.cancelled.Load() }

func TestEsiurDotnetClientKeepsDeadlinesWithAGoNode(t *testing.T) {
	dll := dotnetInterop(t)
	node := host(t, ServerConfig{})
	probe := &DotnetDeadline{}
	must(t, node.warehouse.Put(context.Background(), "sys/deadline", probe))

	cmd := exec.CommandContext(within(t, 60*time.Second), "dotnet", dll)
	cmd.Env = append(os.Environ(), "ESIUR_INTEROP_CLIENT_ENDPOINT="+node.ws, "ESIUR_INTEROP_CLIENT_MODE=deadline")
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("the esiur-dotnet client failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}
	for _, part := range []string{"EXCEEDED-OK", "INTIME-OK", "OK"} {
		if !strings.Contains(stdout.String(), "ESIUR-DOTNET-DEADLINE-"+part) {
			t.Fatalf("the esiur-dotnet client did not print ESIUR-DOTNET-DEADLINE-%s:\n%s", part, stdout.String())
		}
	}
	if probe.Started() != 2 || probe.Cancelled() != 1 {
		t.Fatalf("%d calls ran and %d were cancelled", probe.Started(), probe.Cancelled())
	}
}

// FP8 tensors and the well-known QuantizedTensor record with esiur-dotnet
// (docs/tensor-quantized.md, "Live exchange"), both ways. As a node the program hosts
// sys/quantized (interop/QuantizedProbe.cs): Small (Tensor<Float8E4M3>), Wide
// (Tensor<Float8E5M2>), Weights (the first example under "Bytes"), NegateAndDouble and Broken,
// whose result breaks rule 3. As a client in the "quantized" mode it runs
// interop/QuantizedClient.cs, which leases arguments above 1024 bytes, against a node that hosts
// the same members under the names of the esiur-ts node and leases results above 1024 bytes.

// isQuantizedType reports whether a declared type is the built-in record, nullable or not.
func isQuantizedType(declared data.Tru) bool {
	return reflect.DeepEqual(declared, data.T.QuantizedTensor) || reflect.DeepEqual(declared, data.T.Nullable(data.T.QuantizedTensor))
}

func TestAGoClientWithoutARegistryExchangesQuantizedTensorsWithAnEsiurDotnetNode(t *testing.T) {
	endpoint := startDotnetNode(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	// Below the 4096 bytes of the per-channel values: the node leases them in the result.
	parser := DefaultParserConfig()
	parser.MaximumAllocationSize = 2048
	c, err := Connect(ctx, endpoint, Config{Parser: &parser})
	must(t, err)
	defer c.Close()
	if c.registry != nil {
		t.Fatal("the client has a TypeRegistry")
	}
	probe, err := c.Get(ctx, "sys/quantized")
	must(t, err)

	// The declarations name the built-in definition, which was never fetched.
	weightsDef, _ := probe.TypeDef().FindProperty("Weights")
	negateDef, _ := probe.TypeDef().FindFunction("NegateAndDouble")
	if weightsDef == nil || !isQuantizedType(weightsDef.ValueType) {
		t.Fatalf("Weights is declared %v", weightsDef)
	}
	if negateDef == nil || !isQuantizedType(negateDef.ReturnType) || !isQuantizedType(negateDef.Arguments[0].ValueType) {
		t.Fatalf("NegateAndDouble is declared %v", negateDef)
	}

	// FP8 properties, as the bits they have.
	small, ok := data.TensorData[data.Float8E4M3](probe.Value("Small"))
	if !ok || !reflect.DeepEqual(small, []data.Float8E4M3{0x38, 0xC0, 0x7E, 0x7F, 0x01, 0x80}) {
		t.Fatalf("Small %#v", probe.Value("Small"))
	}
	wide, ok := data.TensorData[data.Float8E5M2](probe.Value("Wide"))
	if !ok || !reflect.DeepEqual(wide, []data.Float8E5M2{0x3C, 0xC0, 0x7B, 0x7C, 0x7E, 0x01}) {
		t.Fatalf("Wide %#v", probe.Value("Wide"))
	}
	// The QuantizedTensor property: the first example under "Bytes".
	weights := &data.QuantizedTensor{Blocks: data.QuantizedPerAxis(2, 0), Scale: data.MustTensor([]int{2}, []float32{0.5, 0.25}),
		Values: data.MustTensor([]int{2, 3}, []int8{1, -2, 3, -4, 5, -6})}
	sameRecord(t, "Weights", probe.Value("Weights"), weights)
	if record, ok := probe.Value("Weights").(*data.QuantizedTensor); ok {
		dequantized, err := record.Dequantize()
		must(t, err)
		if !reflect.DeepEqual(dequantized.Data, []float32{0.5, -1, 1.5, -1, 1.25, -1.5}) {
			t.Fatalf("Weights dequantizes to %v", dequantized.Data)
		}
	}

	// FP8 bit patterns, NaN and -0 among them, negated by the node; the scale doubled.
	for _, element := range []data.TruIdentifier{data.TruFloat8E4M3, data.TruFloat8E5M2} {
		given, negated := fp8Records(element)
		v, err := probe.Invoke(ctx, "NegateAndDouble", given)
		must(t, err)
		sameRecord(t, "NegateAndDouble of "+element.String(), v, negated)
	}
	perAxis := &data.QuantizedTensor{Blocks: data.QuantizedPerAxis(2, 1), Scale: data.MustTensor([]int{5}, []float32{0.5, 3, 0.125, 7, 1.5}),
		Values: data.MustTensor([]int{1, 5}, []data.Float8E5M2{0x3C, 0x7E, 0x80, 0x7B, 0x01})}
	v, err := probe.Invoke(ctx, "NegateAndDouble", perAxis)
	must(t, err)
	sameRecord(t, "NegateAndDouble of a per-axis record", v, requantize(perAxis))

	// Per-channel Int8 values above the inline limit of both sides: a head the node reads as a
	// field of an argument (position 6), and one this client loads as a field of the result
	// (position 8).
	c.SetInlineTensorLimit(1024)
	ids := allocated(c)
	reads := serveCounting(c)
	large := perChannelInt8(64, 64)
	v, err = probe.Invoke(ctx, "NegateAndDouble", large)
	must(t, err)
	sameRecord(t, "NegateAndDouble of per-channel Int8", v, requantize(large))
	if got := ids(); len(got) != 1 || reads.count.Load() == 0 {
		t.Fatalf("leased %v and served %d reads", got, reads.count.Load())
	}

	// The handle API, and QuantizedTensorFromLeased.
	v, err = probe.InvokeLeased(ctx, "NegateAndDouble", large)
	must(t, err)
	leased, ok := v.(*data.LeasedRecord)
	if !ok || leased.Definition.ID != data.QuantizedTensorTypeDefID {
		t.Fatalf("the handle API answered %#v", v)
	}
	handle, ok := leased.Values[3].(*TensorLease[int8])
	if !ok || handle.Head().String() != "Tensor<Int8>[64,64]" {
		t.Fatalf("Values is %#v", leased.Values[3])
	}
	loaded, err := data.QuantizedTensorFromLeased(ctx, leased)
	must(t, err)
	sameRecord(t, "the record from its leases", loaded, requantize(large))
	handle.Release()

	// A record that breaks a rule: refused here before anything is sent, and by the node on
	// receipt with the same message when it is sent unchecked, inline or leased.
	const message = "QuantizedTensor `Width` must be 0 without a packing, not 3."
	broken := func(values data.AnyTensor) *data.QuantizedTensor {
		return &data.QuantizedTensor{Scale: data.MustTensor([]int{}, []float32{1}), Values: values, Width: 3}
	}
	inline := broken(data.MustTensor([]int{3}, []int8{1, 2, 3}))
	var refused *data.QuantizedTensorError
	if _, err := probe.Invoke(ctx, "NegateAndDouble", inline); !errors.As(err, &refused) || err.Error() != message {
		t.Fatalf("the proxy sent the argument: %v", err)
	}
	target := []any{probe.InstanceID(), uint16(negateDef.Index)}
	_, err = c.sendCall(ctx, packet.InvokeFunction, target, []any{inline}, CallOptions{}, false)
	quantizedRefusalOf(t, "the node took the inline argument", err, message)
	before := reads.count.Load()
	_, err = c.sendCall(ctx, packet.InvokeFunction, target, []any{broken(data.MustTensor([]int{64, 64}, make([]int8, 64*64)))}, CallOptions{}, false)
	quantizedRefusalOf(t, "the node took the leased argument", err, message)
	if reads.count.Load() != before {
		t.Fatal("the node read the values of a record it refused from their head")
	}

	// A result that breaks rule 3 is answered as an execution error by the node.
	_, err = probe.Invoke(ctx, "Broken")
	quantizedRefusalOf(t, "Broken", err, "QuantizedTensor `Scale` must not be null.")
	noLeasesLeft(t, c)
}

// DotnetQuantized is what interop/QuantizedClient.cs uses at sys/quantized.
type DotnetQuantized struct {
	resource.Base
	Small   resource.Property[*data.Tensor[data.Float8E4M3]]
	Wide    resource.Property[*data.Tensor[data.Float8E5M2]]
	Weights resource.Property[*data.QuantizedTensor]
}

func (*DotnetQuantized) FunctionNames() map[string]string {
	return map[string]string{"NegateAndDouble": "negateAndDouble", "Broken": "broken"}
}

// NegateAndDouble negates every FP8 element of the values and doubles the scale.
func (*DotnetQuantized) NegateAndDouble(x *data.QuantizedTensor) *data.QuantizedTensor {
	return requantize(x)
}

// Broken returns a record that breaks rule 3: the node refuses to send it.
func (*DotnetQuantized) Broken() *data.QuantizedTensor {
	return &data.QuantizedTensor{Values: data.MustTensor([]int{2}, []int8{1, 2})}
}

func TestEsiurDotnetClientExchangesQuantizedTensorsWithAGoNode(t *testing.T) {
	dll := dotnetInterop(t)
	node := host(t, ServerConfig{InlineTensorLimit: 1024})
	q := &DotnetQuantized{}
	// 1, -2, 448, NaN, the smallest subnormal and -0.
	q.Small.Init(data.MustTensor([]int{6}, []data.Float8E4M3{0x38, 0xC0, 0x7E, 0x7F, 0x01, 0x80}))
	// 1, -2, 57344, +Infinity, NaN and the smallest subnormal.
	q.Wide.Init(data.MustTensor([]int{6}, []data.Float8E5M2{0x3C, 0xC0, 0x7B, 0x7C, 0x7E, 0x01}))
	q.Weights.Init(&data.QuantizedTensor{Blocks: data.QuantizedPerAxis(2, 0), Scale: data.MustTensor([]int{2}, []float32{0.5, 0.25}),
		Values: data.MustTensor([]int{2, 3}, []int8{1, -2, 3, -4, 5, -6})})
	must(t, node.warehouse.Put(context.Background(), "sys/quantized", q))

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "dotnet", dll)
	cmd.Env = append(os.Environ(), "ESIUR_INTEROP_CLIENT_ENDPOINT="+node.ws, "ESIUR_INTEROP_CLIENT_MODE=quantized")
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("the esiur-dotnet client failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}
	var printed []string
	for _, line := range strings.Split(strings.ReplaceAll(stdout.String(), "\r", ""), "\n") {
		if strings.HasPrefix(line, "ESIUR-DOTNET-QUANTIZED-") {
			printed = append(printed, line)
		}
	}
	want := []string{"ESIUR-DOTNET-QUANTIZED-PROPERTIES-OK", "ESIUR-DOTNET-QUANTIZED-FP8-OK",
		"ESIUR-DOTNET-QUANTIZED-LEASED-OK", "ESIUR-DOTNET-QUANTIZED-OK"}
	if !reflect.DeepEqual(printed, want) {
		t.Fatalf("the client printed %v, want %v:\n%s", printed, want, stdout.String())
	}
}

// Ragged tensors with esiur-dotnet (docs/tensor-ragged.md, "Protocol"), both ways. As a node the
// program hosts sys/ragged (interop/RaggedProbe.cs): Tokens, rows of 2, 3 and 1 Float32 sent
// inline; Large, 40 entries of 256 Float32 in rows of 10, 0, 20 and 10, above the client's 16 KiB
// allocation limit; Total and Make. As a client in the "ragged" mode it runs
// interop/RaggedClient.cs, which accepts 16 KiB in one value and leases arguments above 1024
// bytes, against a node that hosts the same members under the names of the esiur-ts node.

const dotnetRaggedWidth = 256

// dotnetRagged is RaggedLive.Counting: rows of the given lengths, width elements to an entry
// (none for 0), element i being i.
func dotnetRagged(width int, lengths ...int) *data.RaggedTensor[float32] {
	offsets := make([]uint32, len(lengths)+1)
	for i, n := range lengths {
		offsets[i+1] = offsets[i] + uint32(n)
	}
	last := int(offsets[len(lengths)])
	shape, valuesShape, count := []int{len(lengths), data.RaggedDim}, []int{last}, last
	if width > 0 {
		shape, valuesShape, count = append(shape, width), append(valuesShape, width), last*width
	}
	return data.MustRaggedTensor(shape, [][]uint32{offsets}, data.MustTensor(valuesShape, countingFloats(0, count)))
}

func TestGoClientExchangesRaggedTensorsWithAnEsiurDotnetNode(t *testing.T) {
	endpoint := startDotnetNode(t)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cfg := smallClient(0)
	cfg.InlineTensorLimit = 1024
	c, err := Connect(ctx, endpoint, cfg)
	must(t, err)
	defer c.Close()
	probe, err := c.Get(ctx, "sys/ragged")
	must(t, err)
	tokens, large := memberOf(t, probe, "tokens"), memberOf(t, probe, "large")
	totalName, makeName := memberOf(t, probe, "total"), memberOf(t, probe, "make")

	// The names as the node declares them, which the messages use.
	p, _ := probe.TypeDef().FindProperty(large)
	tokensDef, _ := probe.TypeDef().FindProperty(tokens)
	large, tokens = p.Name, tokensDef.Name
	if declared := p.ValueType.WithNullable(false).String(); declared != "Ragged<Float32>[*,~,256]" {
		t.Fatalf("%s is declared %s", large, declared)
	}

	// A small ragged property arrives inline.
	offsets, values := floatRowsOf(t, probe.Value(tokens))
	if r := probe.Value(tokens).(*data.RaggedTensor[float32]); r.String() != "Ragged<Float32>[3,~]" ||
		!reflect.DeepEqual(offsets, []uint32{0, 2, 5, 6}) || !reflect.DeepEqual(values, countingFloats(0, 6)) {
		t.Fatalf("%s is %s with %v and %v", tokens, r, offsets, values)
	}

	// One above this client's limit arrives as a head with its offsets, and loads.
	want := dotnetRagged(dotnetRaggedWidth, 10, 0, 20, 10)
	head := probe.TensorHead(large)
	if head == nil || head.Ragged == nil || probe.Value(large) != nil ||
		head.DescribeWithValues() != "Ragged<Float32>[4,~,256] with values Tensor<Float32>[40,256]" ||
		!reflect.DeepEqual(head.Ragged.Offsets, [][]uint32{{0, 10, 10, 30, 40}}) {
		t.Fatalf("%s arrived as %v, head %v", large, probe.Value(large), head)
	}
	loaded, err := probe.LoadValue(ctx, large, nil)
	must(t, err)
	offsets, values = floatRowsOf(t, loaded)
	if !reflect.DeepEqual(offsets, want.Offsets[0]) || !reflect.DeepEqual(values, want.Values.Data) {
		t.Fatalf("loaded %v and %d elements", offsets, len(values))
	}
	must(t, probe.UnloadTensor(large))

	// Rows of the unloaded property: one run of its values tensor.
	rows, err := probe.GetRows(ctx, large, 0, 2)
	must(t, err)
	wantRows, _ := want.Rows(0, 2)
	offsets, values = floatRowsOf(t, rows)
	if rows.String() != "Ragged<Float32>[2,~,256]" || !reflect.DeepEqual(offsets, []uint32{0, 10, 10}) ||
		!reflect.DeepEqual(values, wantRows.(*data.RaggedTensor[float32]).Values.Data) {
		t.Fatalf("rows 0 and 1 are %s with %v and %d elements", rows, offsets, len(values))
	}
	_, err = probe.GetRows(ctx, large, 3, 2)
	errorIs(t, err, fmt.Sprintf("Property `%s` has 4 rows; GetRows cannot read 2 rows from row 3.", large))

	// Rows written keep their lengths, and land in the node's rows.
	revision, err := probe.SetRows(ctx, tokens, 1, data.RaggedFromRows([]float32{20, 21, 22}, []float32{23}))
	must(t, err)
	eventually(t, func() bool { return probe.Age(tokens) >= revision })
	if _, values := floatRowsOf(t, probe.Value(tokens)); !reflect.DeepEqual(values, []float32{0, 1, 20, 21, 22, 23}) {
		t.Fatalf("%s is %v after SetRows", tokens, values)
	}
	_, err = probe.SetRows(ctx, tokens, 1, data.RaggedFromRows([]float32{1}, []float32{2}))
	errorIs(t, err, fmt.Sprintf("Item [0] has 1 entries where the offsets of `%s` give 3; SetRows keeps the row lengths.", tokens))

	// A ragged value as the Value of a region write is refused by the node with ParseError.
	_, err = c.Request(ctx, packet.SetPropertyRegion, probe.InstanceID(), uint16(p.Index), nil, []uint32{0, 0}, dotnetRagged(0, 1))
	var refused *core.Error
	if !errors.As(err, &refused) || refused.Type != core.Management || refused.Code != core.ParseError {
		t.Fatalf("a ragged region value was answered with %v", err)
	}

	// Ragged arguments inline and leased (the values above the inline limit, the offsets inline
	// with the head), and a result the node leases above this client's limit.
	sum, err := probe.Invoke(ctx, totalName, dotnetRagged(0, 2, 3, 1))
	must(t, err)
	if !numberIs(sum, 15) {
		t.Fatalf("%s of an inline ragged value is %v", totalName, sum)
	}
	ids := allocated(c)
	sum, err = probe.Invoke(ctx, totalName, want)
	must(t, err)
	expected := 0.0
	for _, v := range want.Values.Data {
		expected += float64(v)
	}
	if !numberIs(sum, expected) || len(ids()) != 1 {
		t.Fatalf("%s of a leased ragged value is %v (leased %v), want %v", totalName, sum, ids(), expected)
	}
	made, err := probe.Invoke(ctx, makeName, int32(3))
	must(t, err)
	offsets, values = floatRowsOf(t, made)
	if !reflect.DeepEqual(offsets, []uint32{0, 0, 10, 30}) || !reflect.DeepEqual(values, countingFloats(0, 30*dotnetRaggedWidth)) {
		t.Fatalf("%s gave %v and %d elements", makeName, offsets, len(values))
	}
	noLeasesLeft(t, c)
}

// DotnetRagged is what interop/RaggedClient.cs uses at sys/ragged.
type DotnetRagged struct {
	resource.Base
	Tokens resource.Property[*data.RaggedTensor[float32]] `esiur:"tokens,regionwritable" tensor:"[*,~]"`
	Large  resource.Property[*data.RaggedTensor[float32]] `esiur:"large,regionwritable" tensor:"[*,~,256]"`
}

func (*DotnetRagged) FunctionNames() map[string]string {
	return map[string]string{"Total": "total", "Make": "make"}
}

// Total is the sum of the elements.
func (*DotnetRagged) Total(x *data.RaggedTensor[float32]) float64 {
	sum := 0.0
	for _, v := range x.Values.Data {
		sum += float64(v)
	}
	return sum
}

// Make is rows of 0, 10, 20, 0, ... entries of 256 elements.
func (*DotnetRagged) Make(rows int32) *data.RaggedTensor[float32] {
	lengths := make([]int, rows)
	for i := range lengths {
		lengths[i] = i % 3 * 10
	}
	return dotnetRagged(dotnetRaggedWidth, lengths...)
}

func TestEsiurDotnetClientExchangesRaggedTensorsWithAGoNode(t *testing.T) {
	dll := dotnetInterop(t)
	node := host(t, ServerConfig{})
	r := &DotnetRagged{}
	r.Tokens.Init(dotnetRagged(0, 2, 3, 1))
	r.Large.Init(dotnetRagged(dotnetRaggedWidth, 10, 0, 20, 10))
	must(t, node.warehouse.Put(context.Background(), "sys/ragged", r))

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "dotnet", dll)
	cmd.Env = append(os.Environ(), "ESIUR_INTEROP_CLIENT_ENDPOINT="+node.ws, "ESIUR_INTEROP_CLIENT_MODE=ragged")
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("the esiur-dotnet client failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}
	var printed []string
	for _, line := range strings.Split(strings.ReplaceAll(stdout.String(), "\r", ""), "\n") {
		if strings.HasPrefix(line, "ESIUR-DOTNET-RAGGED-") {
			printed = append(printed, line)
		}
	}
	want := []string{"ESIUR-DOTNET-RAGGED-PROPERTIES-OK", "ESIUR-DOTNET-RAGGED-ROWS-OK",
		"ESIUR-DOTNET-RAGGED-CALLS-OK", "ESIUR-DOTNET-RAGGED-OK"}
	if !reflect.DeepEqual(printed, want) {
		t.Fatalf("the client printed %v, want %v:\n%s", printed, want, stdout.String())
	}
	// The rows the client wrote.
	if got := r.Tokens.Get().Values.Data; !reflect.DeepEqual(got, []float32{0, 1, 10, 11, 12, 13}) {
		t.Fatalf("the node has %v", got)
	}
}
