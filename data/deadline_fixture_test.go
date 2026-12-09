package data_test

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"strconv"
	"testing"

	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
)

// The section callDeadlines of the shared vectors (testdata/tensor-v1.json,
// docs/call-deadline.md, "Conformance"): the call requests with a Deadline compose to their
// packets and read back with it, and a Deadline that is none is refused with the message of the
// document.

type deadlineEntry struct {
	Name       string `json:"name"`
	Request    string `json:"request"`
	CallbackID uint32 `json:"callbackId"`
	Target     struct {
		ResourceID *uint32 `json:"resourceId"`
		TypeID     *string `json:"typeId"`
		Index      *uint16 `json:"index"`
		Procedure  *string `json:"procedure"`
	} `json:"target"`
	Arguments []struct {
		Value json.RawMessage `json:"value"`
	} `json:"arguments"`
	Leases   []uint32 `json:"leases"`
	Deadline *uint32  `json:"deadline"`
	Composed bool     `json:"composed"`
	Error    *string  `json:"error"`
	Packet   string   `json:"packet"`
}

func (e *deadlineEntry) targets() []any {
	switch e.Request {
	case "InvokeFunction":
		return []any{*e.Target.ResourceID, *e.Target.Index}
	case "StaticCall":
		return []any{must(strconv.ParseUint(*e.Target.TypeID, 10, 64)), *e.Target.Index}
	}
	return []any{*e.Target.Procedure}
}

func TestCallDeadlinesOfTheFixture(t *testing.T) {
	var f struct {
		CallDeadlines []deadlineEntry `json:"callDeadlines"`
	}
	if err := json.Unmarshal(must(os.ReadFile("testdata/tensor-v1.json")), &f); err != nil {
		t.Fatal(err)
	}
	composed, refused := 0, 0
	for _, e := range f.CallDeadlines {
		if e.Composed {
			composed++
		}
		if e.Error != nil {
			refused++
		}
		t.Run(e.Name, func(t *testing.T) {
			action := callRequests[e.Request]
			registry := leaseRegistry(t)
			if e.Composed {
				args := []any{}
				for _, arg := range e.Arguments {
					args = append(args, leaseValue(t, registry, arg.Value))
				}
				value, leases, err := (&data.Composer{Types: registry}).ComposeCallRequestWithin(e.targets(), args, 0, e.Deadline)
				if err != nil || len(leases) != len(e.Leases) {
					t.Fatalf("composes with leases %v (%v)", leases, err)
				}
				if got := hex.EncodeToString(must(packet.ComposeRequest(action, e.CallbackID, value))); got != e.Packet {
					t.Fatalf("composes to\n%s, want\n%s", got, e.Packet)
				}
			}

			b := fromHex(t, e.Packet)
			p := readPacket(t, b, packet.MethodRequest, action)
			if p.CallbackID != e.CallbackID {
				t.Fatalf("callback id %d", p.CallbackID)
			}
			count, _ := packet.CallTargetCount(action)
			told := []uint32{}
			read, err := (&data.Parser{Limits: data.DefaultLimits(), Types: registry}).ParseCallRequest(b, 5, count, 0,
				func(milliseconds uint32) { told = append(told, milliseconds) })
			if e.Error != nil {
				if !errors.Is(err, data.ErrParse) || err.Error() != *e.Error || *e.Error != data.LeaseErrors.Deadline || len(told) != 0 {
					t.Fatalf("reads with %v, want %q", err, *e.Error)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(read.Arguments) != len(e.Arguments) || len(read.Leases) != len(e.Leases) {
				t.Fatalf("reads as %+v", read)
			}
			for i, arg := range read.Arguments {
				if got, want := describeLease(t, arg), comparableLease(t, e.Arguments[i].Value); !sameJSON(t, got, want) {
					t.Fatalf("argument %d reads as %v, want %v", i, got, want)
				}
			}
			if e.Deadline == nil {
				if read.Deadline != nil || len(told) != 0 {
					t.Fatalf("Null reads as a deadline, told %v", told)
				}
				return
			}
			if read.Deadline == nil || *read.Deadline != *e.Deadline || len(told) != 1 || told[0] != *e.Deadline {
				t.Fatalf("the deadline reads as %v, told %v", read.Deadline, told)
			}
		})
	}
	if len(f.CallDeadlines) != 20 || composed != 13 || refused != 5 {
		t.Fatalf("%d entries, %d composed and %d refused", len(f.CallDeadlines), composed, refused)
	}
}

// The errors of a request that breaks several rules: those of Leases, then of Deadline, then of
// Arguments. A Deadline is told before the arguments are read.
func TestTheDeadlineIsReadAfterTheLeasesAndBeforeTheArguments(t *testing.T) {
	for _, c := range []struct {
		what    string
		items   []any
		message string
		told    int
	}{
		{"no deadline", []any{[]any{}, nil}, "", 0},
		{"a deadline", []any{[]any{}, nil, uint8(9)}, "", 1},
		{"an item after it", []any{[]any{}, nil, uint8(9), "x"}, "", 1},
		{"all three are wrong", []any{"x", []uint32{0}, "x"}, data.LeaseErrors.LeaseZero, 0},
		{"the deadline and the arguments are wrong", []any{"x", nil, "x"}, data.LeaseErrors.Deadline, 0},
		{"the arguments are wrong", []any{"x", nil, uint8(9)}, data.LeaseErrors.Arguments, 1},
		{"128 bits in range", []any{[]any{}, nil, data.UInt128{Lo: 250}}, "", 1},
		{"128 bits above it", []any{[]any{}, nil, data.UInt128{Lo: 250, Hi: 1}}, data.LeaseErrors.Deadline, 0},
		{"a negative of 128 bits", []any{[]any{}, nil, data.Int128{Lo: 250, Hi: 1 << 63}}, data.LeaseErrors.Deadline, 0},
	} {
		value := must((&data.Composer{}).Compose(append([]any{uint8(7), uint8(0)}, c.items...)))
		told, message := 0, ""
		if _, err := data.NewParser(nil).ParseCallRequest(value, 0, 2, 0, func(uint32) { told++ }); err != nil {
			message = err.Error()
		}
		if message != c.message || told != c.told {
			t.Errorf("%s: %q, told %d times; want %q, %d", c.what, message, told, c.message, c.told)
		}
	}

	above := uint32(data.MaximumCallDeadline + 1)
	if _, _, err := (&data.Composer{}).ComposeCallRequestWithin([]any{uint32(7), uint16(0)}, nil, 0, &above); err == nil || err.Error() != data.LeaseErrors.Deadline {
		t.Fatalf("a deadline above the bound composes (%v)", err)
	}
}
