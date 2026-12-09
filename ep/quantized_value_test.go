package ep

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// ValueQuantizer declares its QuantizedTensor members by value: the non-nullable form, whose Go
// zero value is a record no rule accepts.
type ValueQuantizer struct {
	resource.Base
	Layer resource.Property[data.QuantizedTensor]
	Label resource.Property[string]
}

func (*ValueQuantizer) FunctionNames() map[string]string {
	return map[string]string{"Quantize": "quantize"}
}

// Quantize fails as a Go function conventionally does, with the zero record beside its error.
func (*ValueQuantizer) Quantize(fail bool) (data.QuantizedTensor, error) {
	if fail {
		return data.QuantizedTensor{}, errors.New("input too small")
	}
	given, _ := fp8Records(data.TruFloat8E4M3)
	return *given, nil
}

func hostValueQuantizer(t *testing.T) (*hostedNode, *ValueQuantizer) {
	t.Helper()
	ctx := context.Background()
	w := resource.NewWarehouse(nil)
	w.RegisterPermissions(security.AllowAll{})
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	q := &ValueQuantizer{}
	q.Label.Init("layer 0")
	must(t, w.Put(ctx, "sys/value", q))
	must(t, w.Open(ctx))
	n := &hostedNode{warehouse: w}
	n.server = NewServer(w, ServerConfig{})
	tcp, err := n.server.ListenTCP("127.0.0.1:0")
	must(t, err)
	n.tcp = "tcp://" + tcp.String()
	t.Cleanup(func() { n.server.Close() })
	return n, q
}

// A function's own error is what its caller gets, not a refusal of the zero record it returned
// beside it; locally through HostedFunction.Call and over the wire.
func TestAFunctionsOwnErrorIsNotHiddenByItsZeroQuantizedTensor(t *testing.T) {
	node, q := hostValueQuantizer(t)
	ctx := timeout(t)

	f := q.Instance().Type.Functions[0]
	if _, err := f.Call(ctx, q, []any{true}); err == nil || err.Error() != "input too small" {
		t.Fatalf("a local call failed with %v", err)
	}
	v, err := f.Call(ctx, q, []any{false})
	must(t, err)
	if _, ok := v.(data.QuantizedTensor); !ok {
		t.Fatalf("a local call returned %#v", v)
	}

	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	proxy, err := c.Get(ctx, "sys/value")
	must(t, err)
	_, err = proxy.Invoke(ctx, "quantize", true)
	var e *core.Error
	if !errors.As(err, &e) || e.Message != "input too small" {
		t.Fatalf("the caller got %v", err)
	}
	given, _ := fp8Records(data.TruFloat8E4M3)
	v, err = proxy.Invoke(ctx, "quantize", false)
	must(t, err)
	sameRecord(t, "quantize", v, given)
}

// An unset Property[data.QuantizedTensor] is read as Null, as an unset record property is in the
// other libraries: the resource still attaches, and its other members are reached.
func TestAnUnsetValueQuantizedTensorPropertyAttachesAsNull(t *testing.T) {
	node, q := hostValueQuantizer(t)
	ctx := timeout(t)
	if v := q.Instance().ValueOf(0); v != nil {
		t.Fatalf("the unset property reads as %#v", v)
	}
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	proxy, err := c.Get(ctx, "sys/value")
	must(t, err)
	if v := proxy.Value("layer"); v != nil {
		t.Fatalf("the unset property arrived as %#v", v)
	}
	if v := proxy.Value("label"); v != "layer 0" {
		t.Fatalf("label is %#v", v)
	}

	// Set still refuses the zero record, and a valid one is read as itself.
	if err := q.Layer.TrySet(data.QuantizedTensor{}); err == nil ||
		err.Error() != "QuantizedTensor `Values` must be a tensor of a quantized element type, not Null." {
		t.Fatalf("Set of the zero record: %v", err)
	}
	given, _ := fp8Records(data.TruFloat8E5M2)
	must(t, q.Layer.TrySet(*given))
	sameRecord(t, "the set property", q.Instance().ValueOf(0), given)
	deadline := time.Now().Add(5 * time.Second)
	for proxy.Value("layer") == nil && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	sameRecord(t, "the set property on the proxy", proxy.Value("layer"), given)
}

// A peer's TypeDef reply that carries an id of the well-known range is refused, and nothing is
// cached under that id: the pinned answer bytes themselves, as a TypeDefByResourceId reply.
func TestAPeersTypeDefReplyWithAWellKnownIDIsRefused(t *testing.T) {
	builtIn, ok := data.WellKnownByID(data.QuantizedTensorTypeDefID)
	if !ok {
		t.Fatal("Esiur.QuantizedTensor is not built in")
	}
	c := NewConnection(Config{})
	peer := &scriptedPeer{t: t, c: c}
	c.Assign(peer)
	t.Cleanup(func() { c.NetworkClose(peer) })

	fetch := async(func() (*resource.TypeDef, error) { return c.FetchTypeDefByResourceID(context.Background(), 5) })
	id, _ := peer.next(packet.TypeDefByResourceID)
	peer.reply(id, builtIn.Answer)
	td, err := fetch.wait(t)
	var e *core.Error
	if td != nil || !errors.As(err, &e) || e.Type != core.Management || e.Code != core.ParseError ||
		e.Message != "TypeDef 18446744073709551361 is well-known and is never taken from a peer." {
		t.Fatalf("the reply was taken: %v, %v", td, err)
	}
	c.mu.Lock()
	_, cached := c.typedefs[data.QuantizedTensorTypeDefID]
	c.mu.Unlock()
	if cached || peer.isClosed() {
		t.Fatal("a definition from a peer is cached under the well-known id, or the connection closed")
	}
}
