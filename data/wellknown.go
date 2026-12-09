package data

import (
	"encoding/hex"
	"fmt"
	"reflect"
	"strings"
)

// Well-known definitions (docs/tensor-quantized.md, "Well-known definitions"): TypeDefs every
// Esiur library carries built in, with an id in the reserved range 0xFFFFFFFFFFFFFF00 to
// 0xFFFFFFFFFFFFFFFF, and a name, a kind and members fixed by the protocol documents, not derived
// by reflection. The table is module-level, one per process and independent of any TypeRegistry,
// because a connection's registry is nil by default: every lookup a TypeRegistry answers (ByID,
// ByGoType, DefinitionOf, RecordValues, NameOf) answers a well-known definition first, on a nil
// registry too.
//
// A well-known definition is frozen at 4.0: peers know it from their library, not from each
// other, so its fields are never changed. A later form is a new definition with a new id.

const (
	// WellKnownTypeDefFirst is the first TypeDef id of the range reserved for well-known
	// definitions.
	WellKnownTypeDefFirst uint64 = 0xFFFF_FFFF_FFFF_FF00
	// WellKnownTypeDefLast is the last TypeDef id of the reserved range.
	WellKnownTypeDefLast uint64 = 0xFFFF_FFFF_FFFF_FFFF
	// QuantizedTensorTypeDefID is the TypeDef id of Esiur.QuantizedTensor.
	QuantizedTensorTypeDefID uint64 = 0xFFFF_FFFF_FFFF_FF01
	// QuantizedTensorName is the name of the well-known record QuantizedTensor.
	QuantizedTensorName = "Esiur.QuantizedTensor"
)

// The fixed TypeDefInfo of Esiur.QuantizedTensor in its canonical form (docs/typedef-sync.md):
// Id 0 and no Signature. The signature is computed from these bytes. These are the bytes the
// shared fixture pins; they are held as they are, never composed from the definition.
var quantizedTensorCanonical = strings.Join([]string{
	"910149900146510301c91008000801080208040806080708080809d1012e09010800491545736975722e5175616e7469",
	"7a656454656e736f72080152010b8824510301c90c080008010802080308040805c911080049044178697309008a0183",
	"09000900c826c90c080008010802080308040805c91608014909426c6f636b53697a6509008a010809000900c824c90c",
	"080008010802080308040805c914080249075061636b696e6709008a010309000900c824c90c08000801080208030804",
	"0805c914080349055363616c6509008a03490aff09000900c823c90c080008010802080308040805c913080449065661",
	"6c75657309008a010109000900c822c90c080008010802080308040805c91208054905576964746809008a0108090009",
	"00c826c90c080008010802080308040805c916080649095a65726f506f696e7409008a010109000900424242",
}, "")

// The fixed TypeDefInfo of Esiur.QuantizedTensor as TypeDefById answers it: its id and signature
// in place.
var quantizedTensorAnswer = strings.Join([]string{
	"91015b900158510301c91208000801080208040806080708080809080ad1013e09012001ffffffffffffff4915457369",
	"75722e5175616e74697a656454656e736f72080152010b8824510301c90c080008010802080308040805c91108004904",
	"4178697309008a018309000900c826c90c080008010802080308040805c91608014909426c6f636b53697a6509008a01",
	"0809000900c824c90c080008010802080308040805c914080249075061636b696e6709008a010309000900c824c90c08",
	"0008010802080308040805c914080349055363616c6509008a03490aff09000900c823c90c0800080108020803080408",
	"05c9130804490656616c75657309008a010109000900c822c90c080008010802080308040805c9120805490557696474",
	"6809008a010809000900c826c90c080008010802080308040805c916080649095a65726f506f696e7409008a01010900",
	"090042424220c9ca59f651860602",
}, "")

// quantizedTensorSignature is the signature of Esiur.QuantizedTensor: the hash of its canonical
// form.
const quantizedTensorSignature uint64 = 0x2068651f659cac9

// WellKnownTypeDef is a well-known definition: the definition the codec reads and writes the
// type with, and its fixed TypeDefInfo.
type WellKnownTypeDef struct {
	// Definition is the record as the codec uses it: its fixed id, name and properties, and the
	// Go type values decode to.
	Definition *TypeDefinition
	// Canonical is the TypeDefInfo in its canonical form: Id 0 and no Signature.
	Canonical []byte
	// Answer is the TypeDefInfo as TypeDefById answers it: the id and the signature in place.
	Answer []byte
	// Signature is the signature of the definition, computed from Canonical.
	Signature uint64
}

var wellKnown = buildWellKnown()

func mustHex(text string) []byte {
	b, err := hex.DecodeString(text)
	if err != nil {
		panic(err)
	}
	return b
}

func buildWellKnown() map[uint64]*WellKnownTypeDef {
	goType := reflect.TypeOf(QuantizedTensor{})
	// The members of Esiur.QuantizedTensor, in the order of the table in
	// docs/tensor-quantized.md, each bound to the field of the same name.
	fields := []struct {
		name string
		tru  Tru
	}{
		{"Axis", T.Nullable(T.U8)},
		{"BlockSize", T.U32},
		{"Packing", T.U8},
		{"Scale", T.AnyTensor(T.F32)},
		{"Values", T.Dynamic},
		{"Width", T.U32},
		{"ZeroPoint", T.Dynamic},
	}
	properties := make([]TypeDefProperty, len(fields))
	for i, f := range fields {
		field, ok := goType.FieldByName(f.name)
		if !ok {
			panic("esiur: QuantizedTensor has no field " + f.name)
		}
		properties[i] = TypeDefProperty{Name: f.name, ValueType: f.tru, field: field.Index}
	}
	return map[uint64]*WellKnownTypeDef{
		QuantizedTensorTypeDefID: {
			Definition: &TypeDefinition{
				ID:         QuantizedTensorTypeDefID,
				Kind:       KindRecord,
				Name:       QuantizedTensorName,
				Properties: properties,
				GoType:     goType,
			},
			Canonical: mustHex(quantizedTensorCanonical),
			Answer:    mustHex(quantizedTensorAnswer),
			Signature: quantizedTensorSignature,
		},
	}
}

// IsWellKnownTypeDefID reports a TypeDef id in the range reserved for well-known definitions.
func IsWellKnownTypeDefID(id uint64) bool { return id >= WellKnownTypeDefFirst }

// WellKnownByID is the well-known definition with this id; false when id is not one this
// library has, in the reserved range or not.
func WellKnownByID(id uint64) (*WellKnownTypeDef, bool) {
	w, ok := wellKnown[id]
	return w, ok
}

// WellKnownByName is the well-known definition of this name; false when there is none.
func WellKnownByName(name string) (*WellKnownTypeDef, bool) {
	for _, w := range wellKnown {
		if w.Definition.Name == name {
			return w, true
		}
	}
	return nil, false
}

// wellKnownByGoType is the well-known definition whose values decode to t.
func wellKnownByGoType(t reflect.Type) (*TypeDefinition, bool) {
	if t == nil {
		return nil, false
	}
	for _, w := range wellKnown {
		if w.Definition.GoType == t {
			return w.Definition, true
		}
	}
	return nil, false
}

// wellKnownReferenceError is the parse error of a reference to an id in the reserved range that
// cannot be read: one this library has no definition for, or any as RemoteType64.
func wellKnownReferenceError(id uint64, remote bool) error {
	if remote {
		return parseErr("TypeDef %d is well-known and is referenced as LocalType64.", id)
	}
	return parseErr("TypeDef %d is reserved and not known here.", id)
}

// WellKnownNotFetchedError is the error of a definition for an id in the reserved range that a
// peer sent or that a request would ask a peer for: a well-known definition is never taken from
// a peer.
func WellKnownNotFetchedError(id uint64) error {
	return fmt.Errorf("TypeDef %d is well-known and is never taken from a peer.", id)
}

// RefuseWellKnownRegistration refuses a local registration that would take an id in the reserved
// range or the name, or the Go type, of a well-known definition.
func RefuseWellKnownRegistration(id uint64, name string, goType reflect.Type) error {
	if IsWellKnownTypeDefID(id) {
		return fmt.Errorf("TypeDef id %d is reserved for well-known definitions.", id)
	}
	if _, ok := WellKnownByName(name); ok {
		return fmt.Errorf("TypeDef name %s is reserved for a well-known definition.", name)
	}
	if d, ok := wellKnownByGoType(goType); ok {
		return fmt.Errorf("TypeDef name %s is reserved for a well-known definition.", d.Name)
	}
	return nil
}
