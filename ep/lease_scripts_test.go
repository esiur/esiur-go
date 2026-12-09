package ep

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// The leaseScripts and leaseChoices of the shared tensor vectors (../data/testdata/tensor-v1.json,
// docs/tensor-arguments.md, "Conformance"), replayed against a live connection: the packets of
// the peer are fed to it, the packets it sends are compared byte for byte, and the outcome is
// what it answers or what its call resolves with.

type liveLeaseFixture struct {
	LeaseChoices []struct {
		Name   string `json:"name"`
		Limits struct {
			MaximumAllocationSize int64 `json:"maximumAllocationSize"`
			MaximumPacketSize     int64 `json:"maximumPacketSize"`
			InlineTensorLimit     int64 `json:"inlineTensorLimit"`
			AlreadyInline         int64 `json:"alreadyInline"`
		} `json:"limits"`
		ByteLengths []int64 `json:"byteLengths"`
		OffsetBytes []int64 `json:"offsetBytes"`
		Leased      []bool  `json:"leased"`
		Refused     bool    `json:"refused"`
	} `json:"leaseChoices"`
	LeaseScripts []leaseScript `json:"leaseScripts"`
}

type leaseScript struct {
	Name   string `json:"name"`
	Side   string `json:"side"`
	Opened bool   `json:"opened"`
	Leases []struct {
		LeaseID uint32       `json:"leaseId"`
		Dtype   string       `json:"dtype"`
		Shape   fixtureShape `json:"shape"`
		Offsets [][]uint32   `json:"offsets"`
	} `json:"leases"`
	Limits struct {
		MaximumAllocationSize int `json:"maximumAllocationSize"`
		MaximumPacketSize     int `json:"maximumPacketSize"`
	} `json:"limits"`
	Steps []struct {
		From   string `json:"from"`
		Packet string `json:"packet"`
	} `json:"steps"`
	Expect struct {
		Kind      string  `json:"kind"`
		On        string  `json:"on"`
		ErrorType string  `json:"errorType"`
		Code      int     `json:"code"`
		Message   *string `json:"message"`
		Packet    string  `json:"packet"`
		LeaseID   uint32  `json:"leaseId"`
	} `json:"expect"`
}

func loadLiveLeaseFixture(t *testing.T) *liveLeaseFixture {
	t.Helper()
	raw, err := os.ReadFile("../data/testdata/tensor-v1.json")
	must(t, err)
	var f liveLeaseFixture
	must(t, json.Unmarshal(raw, &f))
	return &f
}

// rawPeer is the far end of a connection, as the bytes of whole packets.
type rawPeer struct {
	t      *testing.T
	c      *Connection
	mu     sync.Mutex
	sent   [][]byte
	seen   int
	closed bool
}

func (s *rawPeer) Start(Receiver)     {}
func (s *rawPeer) RemoteAddr() string { return "raw" }
func (s *rawPeer) Established() bool  { s.mu.Lock(); defer s.mu.Unlock(); return !s.closed }
func (s *rawPeer) Close()             { s.mu.Lock(); s.closed = true; s.mu.Unlock() }
func (s *rawPeer) Send(message []byte) {
	s.mu.Lock()
	s.sent = append(s.sent, append([]byte{}, message...))
	s.mu.Unlock()
}

func (s *rawPeer) feed(message []byte) { s.c.NetworkReceive(s, message) }

// next waits for the next packet the connection sent.
func (s *rawPeer) next() []byte {
	s.t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		s.mu.Lock()
		if s.seen < len(s.sent) {
			b := s.sent[s.seen]
			s.seen++
			s.mu.Unlock()
			return b
		}
		s.mu.Unlock()
		if time.Now().After(deadline) {
			s.t.Fatal("the connection sent nothing")
		}
		time.Sleep(time.Millisecond)
	}
}

func (s *rawPeer) quiet() bool {
	time.Sleep(30 * time.Millisecond)
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.seen == len(s.sent)
}

// leaseProbe is the resource the node scripts call: id 7, function 0.
type leaseProbe struct {
	resource.Base
	calls int
	mu    sync.Mutex
}

func (p *leaseProbe) Take(x *data.Tensor[float32]) float64 {
	p.mu.Lock()
	p.calls++
	p.mu.Unlock()
	return sumOf(x)
}

func (p *leaseProbe) callCount() int { p.mu.Lock(); defer p.mu.Unlock(); return p.calls }

type leaseFiller struct{ resource.Base }

// scriptConnection is the self side of a script: a connection over a raw peer, with the limits
// of the script, hosting the probe at id 7.
func scriptConnection(t *testing.T, e *leaseScript) (*rawPeer, *leaseProbe) {
	t.Helper()
	ctx := context.Background()
	w := resource.NewWarehouse(data.NewTypeRegistry())
	w.RegisterPermissions(security.AllowAll{})
	must(t, w.Put(ctx, "sys", resource.NewMemoryStore()))
	for i := 2; i < 7; i++ {
		must(t, w.Put(ctx, fmt.Sprintf("sys/filler%d", i), &leaseFiller{}))
	}
	probe := &leaseProbe{}
	must(t, w.Put(ctx, "sys/probe", probe))
	must(t, w.Open(ctx))
	instance := resource.InstanceOf(probe)
	if instance.ID != 7 || len(instance.Type.Functions) != 1 || instance.Type.Functions[0].Name != "take" {
		t.Fatalf("the probe is %d with %v", instance.ID, instance.Type.Functions)
	}

	parser := DefaultParserConfig()
	if e.Limits.MaximumAllocationSize != 0 {
		parser.MaximumAllocationSize = e.Limits.MaximumAllocationSize
	}
	if e.Limits.MaximumPacketSize != 0 {
		parser.MaximumPacketSize = e.Limits.MaximumPacketSize
	}
	c := NewConnection(Config{Warehouse: w, Parser: &parser})
	peer := &rawPeer{t: t, c: c}
	if e.Opened {
		c.direction = dirInitiator
	} else {
		c.direction = dirResponder
	}
	c.Assign(peer)
	t.Cleanup(func() { c.NetworkClose(peer) })
	return peer, probe
}

func scriptPacket(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	must(t, err)
	return b
}

func readSent(t *testing.T, b []byte) *packet.Packet {
	t.Helper()
	var p packet.Packet
	if used, err := p.Parse(b, 0, len(b), 0); err != nil || used != len(b) {
		t.Fatalf("the connection sent %x, which is no packet (%v)", b, err)
	}
	return &p
}

// expectErrorReply checks that b is the error reply to callbackID the script expects.
func expectErrorReply(t *testing.T, e *leaseScript, b []byte, callbackID uint32) {
	t.Helper()
	p := readSent(t, b)
	action := packet.ReplyExecutionError
	if e.Expect.ErrorType == "Management" {
		action = packet.ReplyPermissionError
	}
	if p.Method != packet.MethodReply || p.Action != action || p.CallbackID != callbackID {
		t.Fatalf("the connection sent %x; want the %s error reply to %d", b, e.Expect.ErrorType, callbackID)
	}
	// Read under the default limits: the script may have made those of c too small for it.
	value, err := NewConnection(Config{}).Decode(p.Tdu)
	must(t, err)
	items, _ := value.([]any)
	if len(items) != 2 || !numberIs(items[0], float64(e.Expect.Code)) {
		t.Fatalf("the error reply is %v; want code %d", value, e.Expect.Code)
	}
	if e.Expect.Message != nil && items[1] != *e.Expect.Message {
		t.Fatalf("the error reply says %q; want %q", items[1], *e.Expect.Message)
	}
}

func TestTheLeaseScriptsOfTheFixtureAgainstALiveConnection(t *testing.T) {
	scripts := loadLiveLeaseFixture(t).LeaseScripts
	if len(scripts) != 15 {
		t.Fatalf("the fixture has %d lease scripts", len(scripts))
	}
	for i := range scripts {
		e := &scripts[i]
		t.Run(e.Name, func(t *testing.T) {
			peer, probe := scriptConnection(t, e)
			c := peer.c
			ctx := untimed(t)

			// The owner's leases, under the ids of the script: result leases of elements i+0.5.
			for _, lease := range e.Leases {
				if lease.Dtype != "float32" {
					t.Fatalf("a lease of %s", lease.Dtype)
				}
				// A ragged lease serves its values tensor: the last offset of the last ragged
				// dimension, then the sizes after it.
				shape := []int(lease.Shape)
				valuesShape := shape
				if lease.Offsets != nil {
					last := lease.Offsets[len(lease.Offsets)-1]
					for k := len(shape) - 1; k >= 0; k-- {
						if shape[k] == data.RaggedDim {
							valuesShape = append([]int{int(last[len(last)-1])}, shape[k+1:]...)
							break
						}
					}
				}
				count := 1
				for _, n := range valuesShape {
					count *= n
				}
				values := make([]float32, count)
				for j := range values {
					values[j] = float32(j) + 0.5
				}
				var source any = data.MustTensor(valuesShape, values)
				if lease.Offsets != nil {
					ragged, err := data.NewRaggedTensor(shape, lease.Offsets, source.(*data.Tensor[float32]))
					must(t, err)
					source = ragged
				}
				id := lease.LeaseID
				hooks(c, func(l *leaseTables) { l.nextID = id })
				ids, err := c.leases.registerOwnedLeases([]any{source}, nil)
				must(t, err)
				if !reflect.DeepEqual(ids, []uint32{id}) {
					t.Fatalf("registered %v, want %d", ids, id)
				}
			}
			owned := c.leases.ownedCount()

			// The caller's call: Tensor<Float32>[2,3] leased as the only argument of function 0 of
			// resource 7, callback id 5.
			var call *settled[any]
			x := data.MustTensor([]int{2, 3}, make([]float32, 6))
			if e.Side == "caller" {
				c.SetInlineTensorLimit(1)
				c.mu.Lock()
				c.callbackCounter = 4
				c.mu.Unlock()
				call = async(func() (any, error) { return c.Invoke(ctx, 7, 0, x) })
			}

			var callID, lastRead uint32
			for _, step := range e.Steps {
				b := scriptPacket(t, step.Packet)
				if step.From == "self" {
					if got := peer.next(); !reflect.DeepEqual(got, b) {
						t.Fatalf("the connection sent\n%x, want\n%s", got, step.Packet)
					}
					continue
				}
				p := readSent(t, b)
				if p.Method == packet.MethodRequest && p.Action == packet.GetLeaseRegion {
					lastRead = p.CallbackID
				} else if p.Method == packet.MethodRequest {
					callID = p.CallbackID
				}
				peer.feed(b)
			}

			switch e.Expect.Kind {
			case "error":
				if e.Expect.On == "reply" {
					expectErrorReply(t, e, peer.next(), lastRead)
				} else {
					expectErrorReply(t, e, peer.next(), callID)
					if probe.callCount() != 0 {
						t.Fatal("the function ran")
					}
				}
			case "reply":
				if got := peer.next(); hex.EncodeToString(got) != e.Expect.Packet {
					t.Fatalf("the connection answered\n%x, want\n%s", got, e.Expect.Packet)
				}
			case "ownTensor":
				v, err := call.wait(t)
				if err != nil || v != any(x) {
					t.Fatalf("the call resolved with %v, %v; want the caller's own tensor", v, err)
				}
			case "ignored":
				if !peer.quiet() || c.leases.ownedCount() != owned {
					t.Fatal("an ignored notification was answered or changed the leases")
				}
			default:
				t.Fatalf("an outcome this test does not know: %s", e.Expect.Kind)
			}

			if call != nil {
				if _, err := call.wait(t); err != nil {
					t.Fatalf("the call failed: %v", err)
				}
				if c.leases.ownedCount() != 0 {
					t.Fatal("the argument lease outlived its call")
				}
			}
			if e.Side == "node" {
				eventually(t, func() bool { return c.leases.heldCount() == 0 && c.leases.outstandingReads() == 0 })
			}
			if !peer.quiet() {
				t.Fatalf("the connection sent more: %x", peer.next())
			}
			if !peer.Established() || !c.IsConnected() {
				t.Fatal("the script closed the connection")
			}
		})
	}
}

func TestTheLeaseChoicesOfTheFixtureAgainstALiveConnection(t *testing.T) {
	replayed := 0
	for _, e := range loadLiveLeaseFixture(t).LeaseChoices {
		t.Run(e.Name, func(t *testing.T) {
			if e.Limits.AlreadyInline != 0 {
				// The count of other inline tensors of a message is the composer's input; a
				// sender counts none (as esiur-ts), so no call reproduces it.
				t.Skip("alreadyInline is no input of a call")
			}
			for _, n := range e.ByteLengths {
				if n > 64<<20 {
					t.Skip("a tensor of this size is not allocated for a test")
				}
			}
			replayed++
			c := NewConnection(Config{})
			peer := &rawPeer{t: t, c: c}
			c.direction = dirInitiator
			c.Assign(peer)
			t.Cleanup(func() { c.NetworkClose(peer) })
			c.mu.Lock()
			if e.Limits.MaximumAllocationSize != 0 {
				c.remoteHeaders[packet.HeaderMaximumAllocationSize] = e.Limits.MaximumAllocationSize
			}
			if e.Limits.MaximumPacketSize != 0 {
				c.remoteHeaders[packet.HeaderMaximumPacketSize] = e.Limits.MaximumPacketSize
			}
			c.mu.Unlock()
			c.SetInlineTensorLimit(e.Limits.InlineTensorLimit)

			// An item with offsets is a ragged value [rows,~] of UInt8 whose offsets take that
			// many bytes, every element in its first row.
			args := make([]any, len(e.ByteLengths))
			for i, n := range e.ByteLengths {
				elements := data.MustTensor([]int{int(n)}, make([]uint8, n))
				args[i] = elements
				if i < len(e.OffsetBytes) && e.OffsetBytes[i] > 0 {
					list := make([]uint32, e.OffsetBytes[i]/4)
					for k := 1; k < len(list); k++ {
						list[k] = uint32(n)
					}
					ragged, err := data.NewRaggedTensor([]int{len(list) - 1, data.RaggedDim}, [][]uint32{list}, elements)
					must(t, err)
					args[i] = ragged
				}
			}
			call := async(func() (any, error) { return c.Invoke(timeout(t), 7, 0, args...) })
			if e.Refused {
				// Sender rule 6: nothing is sent, and the call fails with ParserLimitExceeded.
				_, err := call.wait(t)
				var refused *core.Error
				if !errors.As(err, &refused) || refused.Code != core.ParserLimitExceeded || refused.Type != core.Management {
					t.Fatalf("the call failed with %v", err)
				}
				if !peer.quiet() {
					t.Fatalf("the connection sent %x", peer.next())
				}
				return
			}
			p := readSent(t, peer.next())
			read, err := c.Parser().ParseCallValue(p.Tdu.Bytes(), 0, 2, c.ownLeaseParity())
			must(t, err)
			leased := make([]bool, len(e.ByteLengths))
			for _, lease := range read.Leases {
				leased[lease.Argument] = true
			}
			if !reflect.DeepEqual(leased, append([]bool{}, e.Leased...)) {
				t.Fatalf("leased %v, want %v", leased, e.Leased)
			}
			completed, err := packet.ComposeReply(packet.ReplyCompleted, p.CallbackID, data.MustCompose(nil))
			must(t, err)
			peer.feed(completed)
			if _, err := call.wait(t); err != nil {
				t.Fatal(err)
			}
			if c.leases.ownedCount() != 0 {
				t.Fatal("an argument lease outlived its call")
			}
		})
	}
	if replayed < 14 {
		t.Fatalf("%d lease choices were replayed", replayed)
	}
}
