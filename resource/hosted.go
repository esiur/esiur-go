package resource

import (
	"context"
	"fmt"
	"reflect"
	"strings"
	"unicode"

	"github.com/esiur/esiur-go/data"
)

// HostedProperty is one exported property of a hosted type.
type HostedProperty struct {
	Name string
	// GoName is the name of the Go field.
	GoName   string
	ReadOnly bool
	// RegionWritable lets a peer change a part of this property's tensor with a region write.
	// It is the `regionwritable` option of the field's `esiur` tag. A region write does not go
	// through Set, so it is refused unless the property says so. It is local to the node and
	// not part of the definition a peer receives.
	RegionWritable bool
	Type           reflect.Type
	// Declared is the type peers are shown: the Go type's, or the tensor of the `tensor` tag.
	Declared data.Tru
	field    []int
}

// HostedFunction is one exported function of a hosted type.
type HostedFunction struct {
	Name string
	// Method is the Go method; its receiver is the resource pointer.
	Method     reflect.Method
	Params     []reflect.Type // excluding the receiver and a leading context.Context
	WithCtx    bool
	ReturnsErr bool
	HasResult  bool
	// Returns and Arguments are the types peers are shown (see FunctionTyper).
	Returns   data.Tru
	Arguments []data.Tru
	// MaximumBytes are the most bytes a leased tensor may have as each argument, 0 for no bound
	// of its own (see Signature).
	MaximumBytes []int64
}

// LeaseParameter reports a parameter that takes the handle of a leased tensor
// (*ep.TensorLease[E], docs/tensor-arguments.md, "Node", step 6) in place of the loaded tensor.
func (f *HostedFunction) LeaseParameter(i int) bool {
	if i < 0 || i >= len(f.Params) {
		return false
	}
	_, ok := data.TensorLeaseElementOf(f.Params[i])
	if !ok {
		_, ok = data.RaggedLeaseElementOf(f.Params[i])
	}
	return ok
}

// MaximumBytesOf is the most bytes a leased tensor may have as argument i; 0 for no bound.
func (f *HostedFunction) MaximumBytesOf(i int) int64 {
	if i < 0 || i >= len(f.MaximumBytes) {
		return 0
	}
	return f.MaximumBytes[i]
}

// HostedEvent is one exported event of a hosted type.
type HostedEvent struct {
	Name          string
	AutoDelivered bool
	Type          reflect.Type
	// Declared is the type peers are shown: the Go type's, or the tensor of the `tensor` tag.
	Declared data.Tru
	field    []int
}

// HostedType is a hosted Go type's exported surface: its members by wire index, and the
// definition peers are shown.
type HostedType struct {
	GoType     reflect.Type // the struct type
	ID         uint64
	Info       *data.TypeDefInfo
	TypeDef    *TypeDef
	Properties []HostedProperty
	Functions  []HostedFunction
	Events     []HostedEvent
}

func (h *HostedType) Name() string { return h.Info.Name }

var (
	contextType = reflect.TypeOf((*context.Context)(nil)).Elem()
	errorType   = reflect.TypeOf((*error)(nil)).Elem()
	excluded    = map[string]bool{"Create": true, "Handle": true, "Description": true, "FunctionNames": true, "FunctionTypes": true}
)

// Signature declares the wire types of a function where the Go types do not say enough: a
// *data.Tensor[float32] is a Tensor<Float32> of any rank, and has no shape of its own. A nil
// entry keeps the type of the Go signature.
type Signature struct {
	Returns   data.Tru
	Arguments []data.Tru
	// MaximumBytes declares, per argument, the most bytes a tensor that travels as a head may have
	// (docs/tensor-arguments.md, "Node", step 3): a larger one is refused before any of it is read.
	// 0, or no entry, is no bound of its own. It is local to the node and not part of the
	// definition a peer receives.
	MaximumBytes []int64
}

// FunctionTyper is implemented by a resource type that declares the wire types of some
// functions: it maps Go method names to their signatures.
//
//	func (*Model) FunctionTypes() map[string]resource.Signature {
//		batch := data.T.Tensor(data.T.F32, data.Free, 4)
//		return map[string]resource.Signature{"Scale": {Returns: batch, Arguments: []data.Tru{batch}}}
//	}
type FunctionTyper interface {
	FunctionTypes() map[string]Signature
}

// declaredType is the wire type of a property or event field: the type of its Go value, with
// the shape its `tensor` tag declares. The tag is the shape alone ("[2,3]", "[*,768]") on a
// *data.Tensor[E] field, whose element type is the one of E, and the whole type
// ("Float32[2,3]") on a field that holds any tensor. On a *data.RaggedTensor[E] field the shape
// has a ragged dimension, `tensor:"[*,~,768]"` (docs/tensor-ragged.md); a field that holds any
// value is declared ragged by a shape with "~" or by "Ragged<Int32>[*,~]".
func declaredType(f reflect.StructField, vt reflect.Type, types *data.TypeRegistry) (data.Tru, error) {
	tag, ok := f.Tag.Lookup("tensor")
	if !ok {
		return data.TruOf(vt, types), nil
	}
	element, typed := data.TensorElementOf(vt)
	raggedElement, ragged := data.RaggedElementOf(vt)
	if ragged {
		element, typed = raggedElement, true
	}
	if !typed && vt.Kind() != reflect.Interface {
		return nil, fmt.Errorf("esiur: %s is declared a tensor and holds %s; a tensor member holds a *data.Tensor", f.Name, vt)
	}
	text := strings.TrimSpace(tag)
	if typed && (text == "" || strings.HasPrefix(text, "[")) {
		text = element.String() + text
	}
	if ragged && !strings.HasPrefix(text, "Ragged<") {
		text = "Ragged<" + strings.Replace(text, "[", ">[", 1)
		if !strings.Contains(text, ">") {
			text += ">"
		}
	}
	declared, err := data.ParseTensorDeclaration(text)
	if err != nil {
		return nil, fmt.Errorf("esiur: %s: %w", f.Name, err)
	}
	var declaredElement data.TruIdentifier
	switch d := declared.(type) {
	case data.TensorType:
		if ragged {
			return nil, fmt.Errorf("esiur: %s holds a ragged tensor and is declared %s", f.Name, d)
		}
		declaredElement = d.Element
	case data.RaggedType:
		if typed && !ragged {
			return nil, fmt.Errorf("esiur: %s holds a tensor and is declared %s", f.Name, d)
		}
		declaredElement = d.Element
	}
	if typed && declaredElement != element {
		return nil, fmt.Errorf("esiur: %s holds %s elements and is declared %s", f.Name, element, declared)
	}
	return declared, nil
}

// FunctionNamer is implemented by a resource type that exports some functions under other names
// than LowerCamel of the Go method name: it maps Go method names to exported names.
type FunctionNamer interface {
	FunctionNames() map[string]string
}

func init() {
	t := reflect.TypeOf(&Base{})
	for i := 0; i < t.NumMethod(); i++ {
		excluded[t.Method(i).Name] = true
	}
}

func storeMethods() map[string]bool {
	out := map[string]bool{}
	st := reflect.TypeOf((*Store)(nil)).Elem()
	for i := 0; i < st.NumMethod(); i++ {
		out[st.Method(i).Name] = true
	}
	return out
}

// LowerCamel is the default exported name of a Go member: its first word in lower case
// ("Greet" -> "greet", "URLPath" -> "urlPath", "ID" -> "id").
func LowerCamel(name string) string {
	r := []rune(name)
	n := 0
	for n < len(r) && unicode.IsUpper(r[n]) {
		n++
	}
	switch {
	case n == 0:
		return name
	case n == 1 || n == len(r):
		// "Greet" -> "greet", "ID" -> "id"
	default:
		n-- // "URLPath": keep the "P" of "Path"
	}
	for i := 0; i < n; i++ {
		r[i] = unicode.ToLower(r[i])
	}
	return string(r)
}

func parseTag(f reflect.StructField) (name string, opts map[string]bool) {
	opts = map[string]bool{}
	tag := f.Tag.Get("esiur")
	parts := strings.Split(tag, ",")
	name = strings.TrimSpace(parts[0])
	for _, o := range parts[1:] {
		opts[strings.TrimSpace(o)] = true
	}
	if name == "" {
		name = LowerCamel(f.Name)
	}
	return name, opts
}

// describe builds the definition of the resource type t (a pointer to struct) under id.
func describe(t reflect.Type, id uint64, types *data.TypeRegistry, nameOf data.NameOf) (*HostedType, error) {
	if t.Kind() != reflect.Pointer || t.Elem().Kind() != reflect.Struct {
		return nil, fmt.Errorf("esiur: a resource must be a pointer to a struct, got %s", t)
	}
	st := t.Elem()
	h := &HostedType{GoType: st, ID: id}
	info := &data.TypeDefInfo{ID: id, Kind: data.KindResource, Name: st.Name()}
	if d, ok := reflect.New(st).Interface().(interface{ Description() string }); ok {
		if s := d.Description(); s != "" {
			info.Description = &s
		}
	}

	seen := map[string]bool{}
	for _, f := range reflect.VisibleFields(st) {
		if !f.IsExported() || f.Tag.Get("esiur") == "-" {
			continue
		}
		pt := reflect.PointerTo(f.Type)
		switch {
		case pt.Implements(propertyFieldType):
			name, opts := parseTag(f)
			if seen["p:"+name] {
				return nil, fmt.Errorf("esiur: %s exports two properties named %s", st.Name(), name)
			}
			seen["p:"+name] = true
			vt := reflect.New(f.Type).Interface().(propertyField).valueType()
			declared, err := declaredType(f, vt, types)
			if err != nil {
				return nil, err
			}
			hp := HostedProperty{Name: name, GoName: f.Name, ReadOnly: opts["readonly"], RegionWritable: opts["regionwritable"], Type: vt, Declared: declared, field: f.Index}
			if hp.RegionWritable && hp.ReadOnly {
				return nil, fmt.Errorf("esiur: Property `%s.%s` is read-only and cannot be region writable.", st.Name(), f.Name)
			}
			flags := 0
			if hp.ReadOnly {
				flags = data.PropertyReadOnly
			}
			pi := data.PropertyDefInfo{
				MemberDefInfo: data.MemberDefInfo{Index: len(h.Properties), Name: name, Flags: flags},
				ValueType:     declared,
			}
			if doc := f.Tag.Get("doc"); doc != "" {
				pi.Description = &doc
			}
			h.Properties = append(h.Properties, hp)
			info.Properties = append(info.Properties, pi)
		case pt.Implements(eventFieldType):
			name, opts := parseTag(f)
			if seen["e:"+name] {
				return nil, fmt.Errorf("esiur: %s exports two events named %s", st.Name(), name)
			}
			seen["e:"+name] = true
			vt := reflect.New(f.Type).Interface().(eventField).valueType()
			declared, err := declaredType(f, vt, types)
			if err != nil {
				return nil, err
			}
			he := HostedEvent{Name: name, AutoDelivered: opts["auto"], Type: vt, Declared: declared, field: f.Index}
			flags := 0
			if he.AutoDelivered {
				flags = data.EventAutoDelivered
			}
			ei := data.EventDefInfo{
				MemberDefInfo: data.MemberDefInfo{Index: len(h.Events), Name: name, Flags: flags},
				ArgumentType:  declared,
			}
			if arg := f.Tag.Get("arg"); arg != "" {
				ei.ArgumentName = &arg
			}
			if doc := f.Tag.Get("doc"); doc != "" {
				ei.Description = &doc
			}
			h.Events = append(h.Events, he)
			info.Events = append(info.Events, ei)
		}
	}

	renames := map[string]string{}
	if n, ok := reflect.New(st).Interface().(FunctionNamer); ok {
		renames = n.FunctionNames()
	}
	signatures := map[string]Signature{}
	if n, ok := reflect.New(st).Interface().(FunctionTyper); ok {
		signatures = n.FunctionTypes()
	}
	var skip map[string]bool
	if t.Implements(reflect.TypeOf((*Store)(nil)).Elem()) {
		skip = storeMethods()
	}
	for i := 0; i < t.NumMethod(); i++ {
		m := t.Method(i)
		if excluded[m.Name] || skip[m.Name] || m.Type.IsVariadic() {
			continue
		}
		name := LowerCamel(m.Name)
		if renamed, ok := renames[m.Name]; ok {
			name = renamed
		}
		hf := HostedFunction{Name: name, Method: m}
		in := m.Type.NumIn()
		start := 1
		if in > 1 && m.Type.In(1) == contextType {
			hf.WithCtx = true
			start = 2
		}
		for p := start; p < in; p++ {
			hf.Params = append(hf.Params, m.Type.In(p))
		}
		var result reflect.Type
		switch m.Type.NumOut() {
		case 0:
		case 1:
			if m.Type.Out(0) == errorType {
				hf.ReturnsErr = true
			} else {
				hf.HasResult, result = true, m.Type.Out(0)
			}
		case 2:
			if m.Type.Out(1) != errorType {
				continue // not an exportable shape
			}
			hf.HasResult, hf.ReturnsErr, result = true, true, m.Type.Out(0)
		default:
			continue
		}
		returns := data.Tru(data.T.Void)
		if hf.HasResult {
			returns = data.TruOf(result, types)
		}
		signature := signatures[m.Name]
		if signature.Returns != nil {
			returns = signature.Returns
		}
		if len(signature.Arguments) > len(hf.Params) {
			return nil, fmt.Errorf("esiur: %s.%s takes %d arguments and declares %d", st.Name(), m.Name, len(hf.Params), len(signature.Arguments))
		}
		hf.Returns = returns
		if len(signature.MaximumBytes) > len(hf.Params) {
			return nil, fmt.Errorf("esiur: %s.%s takes %d arguments and declares the size of %d", st.Name(), m.Name, len(hf.Params), len(signature.MaximumBytes))
		}
		hf.MaximumBytes = signature.MaximumBytes
		fi := data.FunctionDefInfo{
			MemberDefInfo: data.MemberDefInfo{Index: len(h.Functions), Name: hf.Name},
			ReturnType:    returns,
			Arguments:     []data.ArgumentDefInfo{},
		}
		for p, pt := range hf.Params {
			declared := data.TruOf(pt, types)
			if p < len(signature.Arguments) && signature.Arguments[p] != nil {
				declared = signature.Arguments[p]
			}
			hf.Arguments = append(hf.Arguments, declared)
			fi.Arguments = append(fi.Arguments, data.ArgumentDefInfo{
				MemberDefInfo: data.MemberDefInfo{Index: p, Name: fmt.Sprintf("arg%d", p)},
				ValueType:     declared,
			})
		}
		h.Functions = append(h.Functions, hf)
		info.Functions = append(info.Functions, fi)
	}
	if info.Properties == nil {
		info.Properties = []data.PropertyDefInfo{}
	}
	if info.Functions == nil {
		info.Functions = []data.FunctionDefInfo{}
	}
	if info.Events == nil {
		info.Events = []data.EventDefInfo{}
	}
	info.Constants = []data.ConstantDefInfo{}
	if err := data.CheckMemberLimits(info); err != nil {
		return nil, err
	}
	sig, err := data.TypeDefSignature(info, nameOf)
	if err != nil {
		return nil, err
	}
	info.Signature = &sig
	h.Info = info
	h.TypeDef = NewTypeDef(info)
	return h, nil
}

// Call runs function f on resource r (a pointer to the hosted struct) with already converted
// arguments.
func (f *HostedFunction) Call(ctx context.Context, r Resource, args []any) (any, error) {
	if len(args) != len(f.Params) {
		return nil, fmt.Errorf("esiur: %s takes %d arguments, got %d", f.Name, len(f.Params), len(args))
	}
	in := []reflect.Value{reflect.ValueOf(r)}
	if f.WithCtx {
		in = append(in, reflect.ValueOf(ctx))
	}
	for i, pt := range f.Params {
		var arg any
		if i < len(args) {
			arg = args[i]
		}
		if i < len(f.Arguments) {
			if err := data.CheckTensor(fmt.Sprintf("Argument `arg%d` of `%s`", i, f.Name), f.Arguments[i], arg); err != nil {
				return nil, err
			}
		}
		// A QuantizedTensor argument is checked by the rules of its own (docs/tensor-quantized.md,
		// "Validation"), whatever the parameter declares.
		if err := data.ValidateQuantized(arg); err != nil {
			return nil, err
		}
		v, err := data.Convert(arg, pt)
		if err != nil {
			return nil, fmt.Errorf("esiur: argument %d of %s: %w", i, f.Name, err)
		}
		in = append(in, v)
	}
	out := f.Method.Func.Call(in)
	// The function's own error comes first: a failing function conventionally returns the zero
	// value beside it, and that value is not checked as a result.
	if f.ReturnsErr {
		if e := out[len(out)-1]; !e.IsNil() {
			return nil, e.Interface().(error)
		}
	}
	var result any
	if f.HasResult {
		result = out[0].Interface()
		if err := data.CheckTensor(fmt.Sprintf("Return value of `%s`", f.Name), f.Returns, result); err != nil {
			return nil, err
		}
		// A QuantizedTensor result that breaks its rules is answered as a refused one is.
		if err := data.ValidateQuantized(result); err != nil {
			return nil, err
		}
	}
	return result, nil
}
