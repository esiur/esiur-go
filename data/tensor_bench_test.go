package data

import (
	"fmt"
	"reflect"
	"testing"
)

// The cost of decoding the elements of a received tensor (decodeTensor converts them one by
// one, so that the code is the same on every byte order), against the floor any decoding has:
// allocating the slice and copying the bytes, which is what a little-endian view would cost.
//
//	go test ./data -run ^$ -bench Tensor -benchmem

var tensorBenchCases = []struct {
	name    string
	element TruIdentifier
	count   int
}{
	{"Float32_1M", TruFloat32, 1 << 20},
	{"Int8_8M", TruInt8, 8 << 20},
	{"Float64_1M", TruFloat64, 1 << 20},
	{"Int16_4M", TruInt16, 4 << 20},
	{"UInt8_8M", TruUInt8, 8 << 20},
}

var tensorBenchSink any

func tensorBenchBytes(element TruIdentifier, count int) []byte {
	b := make([]byte, count*TensorElementSize(element))
	for i := range b {
		b[i] = byte(i*7 + 3)
	}
	return b
}

func BenchmarkDecodeTensor(b *testing.B) {
	for _, c := range tensorBenchCases {
		raw := tensorBenchBytes(c.element, c.count)
		shape := []int{c.count}
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(int64(len(raw)))
			for i := 0; i < b.N; i++ {
				tensorBenchSink = decodeTensor(c.element, shape, raw)
			}
		})
	}
}

// BenchmarkCopyTensorBytes is the floor: a new slice of the same bytes.
func BenchmarkCopyTensorBytes(b *testing.B) {
	for _, c := range tensorBenchCases {
		raw := tensorBenchBytes(c.element, c.count)
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(int64(len(raw)))
			for i := 0; i < b.N; i++ {
				out := make([]byte, len(raw))
				copy(out, raw)
				tensorBenchSink = out
			}
		})
	}
}

// BenchmarkParseTensor is the whole decode of a tensor value, descriptor and all.
func BenchmarkParseTensor(b *testing.B) {
	parser := NewParser(nil)
	parser.Limits.MaximumPayloadLength = 64 << 20
	parser.Limits.MaximumAllocationSize = 64 << 20
	for _, c := range tensorBenchCases {
		raw := tensorBenchBytes(c.element, c.count)
		value := decodeTensor(c.element, []int{c.count}, raw)
		composed, err := Compose(value)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(c.name, func(b *testing.B) {
			b.SetBytes(int64(len(raw)))
			for i := 0; i < b.N; i++ {
				v, err := parser.Parse(composed)
				if err != nil {
					b.Fatal(fmt.Sprint(err))
				}
				tensorBenchSink = v
			}
		})
	}
}

// TestDecodeTensorOnEitherByteOrder checks that the copy of the bytes on a little-endian host
// gives the elements the conversion one by one gives on any host.
func TestDecodeTensorOnEitherByteOrder(t *testing.T) {
	if !littleEndianHost {
		t.Skip("the copy of the bytes is taken on little-endian hosts only")
	}
	for id := TruIdentifier(0); id < 0xFF; id++ {
		size := TensorElementSize(id)
		if size == 0 {
			continue
		}
		raw := tensorBenchBytes(id, 37)
		copied := decodeTensor(id, []int{37}, raw)
		littleEndianHost = false
		converted := decodeTensor(id, []int{37}, raw)
		littleEndianHost = true
		if !reflect.DeepEqual(copied, converted) {
			t.Errorf("%v: the copy of the bytes is not the elements one by one", id)
		}
	}
}
