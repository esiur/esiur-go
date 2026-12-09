package resource

import (
	"log"
	"reflect"
	"sync"

	"github.com/esiur/esiur-go/data"
)

// Property is a property that tells its resource's Instance when it changes, so attached peers
// are notified. Read it with Get and change it with Set.
//
// A tensor property is a Property[*data.Tensor[E]], such as Property[*data.Tensor[float32]]:
// the element type is the one of E, and the field's tag declares the shape, `tensor:"[2,3]"`,
// or `tensor:"[*,768]"` with a free size. Without the tag the property takes any rank. A ragged
// property is a Property[*data.RaggedTensor[E]], whose tag has a ragged dimension,
// `tensor:"[*,~,768]"` (docs/tensor-ragged.md).
type Property[T any] struct {
	mu       sync.RWMutex
	value    T
	instance *Instance
	index    int
	name     string
	declared data.Tru
}

// Get returns the current value.
func (p *Property[T]) Get() T {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.value
}

// Set changes the value and notifies the peers attached to the resource. It panics with a
// *data.TensorDeclarationError when the value is a tensor the property's declaration does not
// accept, and with a *data.QuantizedTensorError when it is a data.QuantizedTensor that breaks
// the rules of its own (docs/tensor-quantized.md, "Validation"); TrySet returns that error
// instead.
func (p *Property[T]) Set(value T) {
	if err := p.TrySet(value); err != nil {
		panic(err)
	}
}

// TrySet is Set that returns the error of a tensor the declaration does not accept, or of a
// QuantizedTensor that breaks its rules. The property keeps its value then, and nobody is
// notified.
func (p *Property[T]) TrySet(value T) error {
	p.mu.Lock()
	if p.declared != nil {
		if err := data.CheckTensor("Property `"+p.name+"`", p.declared, any(value)); err != nil {
			p.mu.Unlock()
			return err
		}
	}
	// A QuantizedTensor is checked whatever the property declares, before it is stored.
	if err := data.ValidateQuantized(any(value)); err != nil {
		p.mu.Unlock()
		return err
	}
	p.value = value
	instance, index := p.instance, p.index
	p.mu.Unlock()
	if instance != nil {
		instance.modified(index, value)
	}
	return nil
}

// Init sets the value without notifying anyone (for initial values).
func (p *Property[T]) Init(value T) {
	p.mu.Lock()
	p.value = value
	p.mu.Unlock()
}

func (p *Property[T]) bind(instance *Instance, index int) {
	p.mu.Lock()
	p.instance, p.index = instance, index
	p.name, p.declared = "", nil
	if instance != nil {
		p.name, p.declared = instance.Type.Properties[index].Name, instance.Type.Properties[index].Declared
	}
	p.mu.Unlock()
}

// getAny is the value the property is sent and read as. An unset Property[data.QuantizedTensor]
// holds the zero record, which no rule accepts; it is read as Null, as an unset record property
// is in the other libraries, so the resource still attaches. A record that was set is never the
// zero one, since Set refuses it.
func (p *Property[T]) getAny() any {
	v := p.Get()
	if q, ok := any(v).(data.QuantizedTensor); ok && reflect.ValueOf(q).IsZero() {
		return nil
	}
	return v
}

func (p *Property[T]) setAny(v reflect.Value) error {
	var value T
	if v.IsValid() {
		if x, ok := v.Interface().(T); ok {
			value = x
		}
	}
	return p.TrySet(value)
}

func (p *Property[T]) valueType() reflect.Type { return reflect.TypeOf((*T)(nil)).Elem() }

type propertyField interface {
	bind(*Instance, int)
	getAny() any
	setAny(reflect.Value) error
	valueType() reflect.Type
}

// Event is an exported event. Raise it with Emit. An event of tensors declares them like a
// property does, with the `tensor` tag.
type Event[T any] struct {
	mu        sync.Mutex
	instance  *Instance
	index     int
	name      string
	declared  data.Tru
	listeners []*func(T)
}

// Emit raises the event: local listeners run, then attached peers that want it are told. It
// panics with a *data.TensorDeclarationError when the value is a tensor the event's declaration
// does not accept, and with a *data.QuantizedTensorError when it is a data.QuantizedTensor that
// breaks the rules of its own; nobody is told then.
func (e *Event[T]) Emit(value T) {
	e.mu.Lock()
	if e.declared != nil {
		if err := data.CheckTensor("Event `"+e.name+"`", e.declared, any(value)); err != nil {
			e.mu.Unlock()
			panic(err)
		}
	}
	if err := data.ValidateQuantized(any(value)); err != nil {
		e.mu.Unlock()
		panic(err)
	}
	listeners := append([]*func(T){}, e.listeners...)
	instance, index := e.instance, e.index
	e.mu.Unlock()
	for _, l := range listeners {
		func() {
			defer func() {
				if r := recover(); r != nil {
					log.Printf("esiur: an event listener failed: %v", r)
				}
			}()
			(*l)(value)
		}()
	}
	if instance != nil {
		instance.eventOccurred(index, value)
	}
}

// Listen calls listener whenever the event is raised in this process; the returned function
// removes it.
func (e *Event[T]) Listen(listener func(T)) (remove func()) {
	e.mu.Lock()
	defer e.mu.Unlock()
	p := &listener
	e.listeners = append(e.listeners, p)
	return func() {
		e.mu.Lock()
		defer e.mu.Unlock()
		for i, l := range e.listeners {
			if l == p {
				e.listeners = append(e.listeners[:i], e.listeners[i+1:]...)
				return
			}
		}
	}
}

func (e *Event[T]) bind(instance *Instance, index int) {
	e.mu.Lock()
	e.instance, e.index = instance, index
	e.name, e.declared = "", nil
	if instance != nil {
		e.name, e.declared = instance.Type.Events[index].Name, instance.Type.Events[index].Declared
	}
	e.mu.Unlock()
}

func (e *Event[T]) valueType() reflect.Type { return reflect.TypeOf((*T)(nil)).Elem() }

type eventField interface {
	bind(*Instance, int)
	valueType() reflect.Type
}

var (
	propertyFieldType = reflect.TypeOf((*propertyField)(nil)).Elem()
	eventFieldType    = reflect.TypeOf((*eventField)(nil)).Elem()
)
