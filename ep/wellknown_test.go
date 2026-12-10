package ep

import (
	"bytes"
	"errors"
	"reflect"
	"testing"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
)

// TypeDefById for a well-known definition is answered from its fixed TypeDefInfo, the bytes the
// shared fixture pins (docs/tensor-quantized.md, "Well-known definitions"); the id is read as the
// 64-bit unsigned number it is.
func TestTypeDefByIDAnswersTheWellKnownDefinition(t *testing.T) {
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()

	builtIn, ok := data.WellKnownByID(data.QuantizedTensorTypeDefID)
	if !ok {
		t.Fatal("Esiur.QuantizedTensor is not built in")
	}
	pinned, err := data.Parse(builtIn.Answer)
	must(t, err)

	// As every definition, the answer travels as raw data holding the TypeDef TDU: here, the
	// pinned bytes themselves.
	answer, err := c.Request(ctx, packet.TypeDefByID, data.QuantizedTensorTypeDefID)
	must(t, err)
	raw, ok := answer.([]byte)
	if !ok || !bytes.Equal(raw, builtIn.Answer) {
		t.Fatalf("answered %#v", answer)
	}
	read, err := c.Parser().Parse(raw)
	must(t, err)
	info, ok := read.(*data.TypeDefInfo)
	if !ok || !reflect.DeepEqual(info, pinned) {
		t.Fatalf("the answer reads as %#v", read)
	}
	if info.ID != data.QuantizedTensorTypeDefID || info.Name != data.QuantizedTensorName || info.Signature == nil ||
		*info.Signature != builtIn.Signature || len(info.Properties) != 6 {
		t.Fatalf("answered %s %d", info.Name, info.ID)
	}

	// An id in the range with no built-in, and an id above 2^63 outside it, are not found; neither
	// is refused as an integer the node cannot read.
	for _, id := range []uint64{data.QuantizedTensorTypeDefID + 1, 1<<63 + 5} {
		_, err := c.Request(ctx, packet.TypeDefByID, id)
		var e *core.Error
		if !errors.As(err, &e) || e.Code != core.TypeDefNotFound {
			t.Fatalf("TypeDef %d: %v", id, err)
		}
	}

	// A client never asks for a well-known definition: it fails at once.
	_, err = c.FetchTypeDef(ctx, data.QuantizedTensorTypeDefID)
	var e *core.Error
	if !errors.As(err, &e) || e.Type != core.Management || e.Code != core.ParseError ||
		e.Message != "TypeDef 18446744073709551361 is well-known and is never taken from a peer." {
		t.Fatalf("fetched a well-known definition: %v", err)
	}
}
