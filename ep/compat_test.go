package ep

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"github.com/esiur/esiur-go/core"
	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/security"
)

// The protocol compatibility contract (esiur-dotnet docs/protocol-compatibility.md): what a
// peer does with what it does not know, and how it says what it can do.

// ---- the Features header ----------------------------------------------------------------------

func TestTheFeaturesHeaderIsATypedListOfUInt16(t *testing.T) {
	for want, features := range map[string][]uint16{
		"8806480601020304": {1, 2, 3, 4},
		"8803480604":       {4},
	} {
		if got := hex.EncodeToString(data.MustCompose(features)); got != want {
			t.Errorf("%v composes as %s, want %s", features, got, want)
		}
	}
	if got := hex.EncodeToString(data.MustCompose(localFeaturesValue())); got != "8803480604" {
		t.Fatalf("this library lists %s", got)
	}
	if packet.HeaderFeatures != 23 {
		t.Fatalf("the Features header is key %d", packet.HeaderFeatures)
	}
}

func TestAFeaturesHeaderIsReadTolerantly(t *testing.T) {
	for name, c := range map[string]struct {
		value any
		want  []Feature
	}{
		"absent":  {nil, nil},
		"as sent": {[]uint16{1, 2, 3, 4}, []Feature{1, 2, 3, 4}},
		// A TypedList<UInt8> decodes to the same Go value as raw data.
		"bytes wide":         {[]uint8{4}, []Feature{4}},
		"signed and wide":    {[]int64{4, 1}, []Feature{4, 1}},
		"a dynamic list":     {[]any{int8(4), uint64(3), uint32(9)}, []Feature{4, 3, 9}},
		"unknown numbers":    {[]any{uint16(4), uint16(900), uint32(70000), int8(-1)}, []Feature{4, 900}},
		"repeated":           {[]uint16{4, 4}, []Feature{4}},
		"empty":              {[]uint16{}, []Feature{}},
		"a string":           {"KeepAlive", nil},
		"a number":           {uint16(4), nil},
		"a list with a text": {[]any{uint16(4), "x"}, nil},
		"a list with a bool": {[]any{true}, nil},
		"a list of floats":   {[]float64{4}, nil},
		"a map":              {data.Map{{Key: uint8(1), Value: uint8(4)}}, nil},
	} {
		got := readFeatures(c.value)
		if len(got) != len(c.want) || (len(got) > 0 && !reflect.DeepEqual(got, c.want)) {
			t.Errorf("%s: read %v, want %v", name, got, c.want)
		}
	}
}

// connectWith runs the initiator handshake against a node with one header replaced.
func connectWith(t *testing.T, node *hostedNode, key uint8, value any) *Connection {
	t.Helper()
	ctx := timeout(t)
	u, err := url.Parse(node.tcp)
	must(t, err)
	c := NewConnection(Config{})
	c.StartInitiatorHandshake(u.Hostname())
	c.setLocalHeader(key, value)
	socket, err := DialTCP(ctx, u.Host)
	must(t, err)
	c.Assign(socket)
	must(t, c.WhenReady(ctx))
	t.Cleanup(c.Close)
	return c
}

func TestFeaturesTravelInTheHandshake(t *testing.T) {
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.ws, Config{})
	must(t, err)
	if got := c.RemoteFeatures(); !reflect.DeepEqual(got, []Feature{FeatureKeepAlive}) {
		t.Fatalf("the node listed %v", got)
	}
	if !c.Supports(FeatureKeepAlive) || c.Supports(FeatureReattach) || c.Supports(FeatureReattachRegions) || c.Supports(FeatureJournal) {
		t.Fatal("the node supports what it did not list, or not what it listed")
	}
	if raw, ok := c.RemoteHeaders()[packet.HeaderFeatures].([]uint16); !ok || !reflect.DeepEqual(raw, []uint16{4}) {
		t.Fatalf("the header arrived as %#v", c.RemoteHeaders()[packet.HeaderFeatures])
	}
	server := node.server.Connections()[0]
	if !server.Supports(FeatureKeepAlive) || len(server.RemoteFeatures()) != 1 {
		t.Fatalf("the client listed %v", server.RemoteFeatures())
	}
	c.Close()
	eventually(t, func() bool { return len(node.server.Connections()) == 0 })

	// A peer that lists nothing, or something that is no list of integers, has no features and
	// is a peer all the same.
	for name, value := range map[string]any{
		"absent": nil, "a string": "everything", "a list of strings": []any{"KeepAlive"},
		"a later list": []any{uint16(4), uint32(100000), uint16(77)},
	} {
		c := connectWith(t, node, packet.HeaderFeatures, value)
		if !c.Supports(FeatureKeepAlive) {
			t.Fatalf("%s: the node's features did not arrive", name)
		}
		eventually(t, func() bool { return len(node.server.Connections()) == 1 })
		server := node.server.Connections()[0]
		want := 0
		if name == "a later list" {
			want = 2
		}
		if got := server.RemoteFeatures(); len(got) != want || server.Supports(FeatureKeepAlive) != (want > 0) {
			t.Fatalf("%s: the node read %v", name, got)
		}
		if _, err := c.ResourceID(timeout(t), "sys/greeter"); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		c.Close()
		eventually(t, func() bool { return len(node.server.Connections()) == 0 })
	}

	// A header key of a later version is ignored.
	c = connectWith(t, node, 200, []any{"later", uint8(1)})
	if _, err := c.ResourceID(timeout(t), "sys/greeter"); err != nil {
		t.Fatal(err)
	}
	// No handshake, no features.
	if got := NewConnection(Config{}).RemoteFeatures(); len(got) != 0 {
		t.Fatalf("a connection without a handshake has features %v", got)
	}
}

// ---- unknown reply codes ----------------------------------------------------------------------

func TestAReplyCodeThisLibraryDoesNotKnowFailsTheRequest(t *testing.T) {
	peer, r := scripted(t)
	for _, action := range []uint8{0x06, 0x07, 0x0B, 0x1F} {
		done := make(chan error, 1)
		go func() {
			_, err := peer.c.Request(context.Background(), packet.Query, "sys")
			done <- err
		}()
		id, _ := peer.next(packet.Query)
		// With a value this version could not decode either.
		peer.feed(packet.ComposeReply(action, id, []byte{0x05}))
		select {
		case err := <-done:
			var e *core.Error
			if !errors.As(err, &e) || e.Type != core.Management || e.Code != core.NotSupported ||
				e.Message != fmt.Sprintf("Reply 0x%02X is not supported.", action) {
				t.Fatalf("reply 0x%02X: %v", action, err)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("reply 0x%02X left the request pending", action)
		}
		peer.c.mu.Lock()
		pending := len(peer.c.requests)
		peer.c.mu.Unlock()
		if pending != 0 || peer.isClosed() {
			t.Fatalf("reply 0x%02X: %d requests pending, closed %v", action, pending, peer.isClosed())
		}
	}
	// The codes of version 2 that do not end a request still do not.
	done := make(chan error, 1)
	go func() {
		_, err := peer.c.Request(context.Background(), packet.Query, "sys")
		done <- err
	}()
	id, _ := peer.next(packet.Query)
	for _, action := range []uint8{packet.ReplyPropagated, packet.ReplyStream, packet.ReplyProgress, packet.ReplyChunk, packet.ReplyWarning} {
		peer.feed(packet.ComposeReply(action, id, data.MustCompose([]any{uint8(1), uint8(2)})))
	}
	select {
	case err := <-done:
		t.Fatalf("a partial reply ended the request: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	peer.reply(id, "done")
	must(t, <-done)

	// A request whose answer is taken in order with the notifications ends the same way.
	load := startLoad(t, r)
	first, _ := peer.chunk(0, 2), peer.chunk(1, 2)
	peer.feed(packet.ComposeReply(0x0C, first, nil))
	load.wait(t)
	if code, message := messageOf(t, load.err); code != core.NotSupported || message != "Reply 0x0C is not supported." {
		t.Fatalf("the load ended with %v", load.err)
	}
}

// ---- notifications whose value cannot be decoded ----------------------------------------------

// rawNotification is a notification whose items are given as they travel, so that one of them
// can be something this version does not know.
func rawNotification(action uint8, items ...[]byte) ([]byte, error) {
	var payload []byte
	for _, item := range items {
		payload = append(payload, item...)
	}
	return packet.ComposeNotification(action, data.ComposeTdu(data.IDList, payload))
}

func scriptedItems(revision uint64, index int) [][]byte {
	return [][]byte{
		data.MustCompose(scriptedID), data.MustCompose(scriptedGeneration), data.MustCompose(revision),
		data.MustCompose(time.Now().UTC()), data.MustCompose(uint16(index)),
	}
}

// Values of a later version: a fixed TDU, an extension, a typed TDU of an index this version
// does not have, and typed values whose TRU it does not know: a reserved composite and a
// reserved primitive. (Every dynamic identifier is taken.)
var laterValues = map[string][]byte{
	"a fixed TDU":      {0x05},
	"an extension TDU": {0xC5 | 0x08, 0x01, 0x00},
	"a typed TDU":      {0x83 | 0x08, 0x01, 0x00},
	"a composite TRU":  {0x80 | 0x08, 0x03, 0x4A, 0x0A, 0x00},
	"a primitive TRU":  {0x80 | 0x08, 0x02, 0x19, 0x00},
}

func TestANotificationWhoseValueCannotBeDecodedIsDropped(t *testing.T) {
	for name, value := range laterValues {
		peer, r := scripted(t)
		// The label, at revision 11.
		peer.feed(rawNotification(packet.PropertyModified, append(scriptedItems(11, 1), value)...))
		if peer.isClosed() {
			t.Fatalf("%s as the value of a property closed the connection", name)
		}
		if r.Value("label") != "a" || r.Age("label") != 3 {
			t.Fatalf("%s was applied: %v at %d", name, r.Value("label"), r.Age("label"))
		}
		// The copy is no longer trusted: the whole state is fetched, as after any update that
		// could not be applied.
		detach, _ := peer.next(packet.DetachResource)
		r.mu.Lock()
		marked, isMarked := r.unsynchronized[1]
		r.mu.Unlock()
		if !isMarked || marked != 11 {
			t.Fatalf("%s: the label is marked %v at %d", name, isMarked, marked)
		}
		peer.reply(detach)
		attach, _ := peer.next(packet.AttachResource)
		head, _ := data.NewTensorHead(data.TruFloat32, 4, 2)
		var snapshot []byte
		for _, part := range []any{uint64(10), time.Now().UTC(), head, uint64(11), time.Now().UTC(), "b"} {
			snapshot = append(snapshot, data.MustCompose(part)...)
		}
		peer.reply(attach, uint64(99), scriptedGeneration, uint64(11), "sys/scripted", uint8(0), snapshot)
		eventually(t, func() bool {
			r.mu.Lock()
			defer r.mu.Unlock()
			return !r.resynchronizing && len(r.unsynchronized) == 0
		})
		if r.Value("label") != "b" || r.Age("label") != 11 || peer.isClosed() {
			t.Fatalf("%s: after the whole state the label is %v at %d", name, r.Value("label"), r.Age("label"))
		}
		// The connection goes on.
		peer.modified(12, 1, "c")
		if r.Value("label") != "c" {
			t.Fatalf("%s: the next change was not applied", name)
		}

		// The elements of a region, and the value of an event.
		peer, r = scripted(t)
		region := append(scriptedItems(11, 0), data.MustCompose(uint64(10)), data.MustCompose([]uint32{0, 0}), value)
		peer.feed(rawNotification(packet.PropertyRegionModified, region...))
		if peer.isClosed() || r.Age("weights") != 10 {
			t.Fatalf("%s as the elements of a region: closed %v, age %d", name, peer.isClosed(), r.Age("weights"))
		}
		peer.next(packet.DetachResource)

		peer, r = scripted(t)
		peer.feed(rawNotification(packet.EventOccurred, append(scriptedItems(11, 0), value)...))
		if peer.isClosed() || !peer.quiet() {
			t.Fatalf("%s as the value of an event: closed %v", name, peer.isClosed())
		}
		// An event is lost and nothing is fetched for it; a stale property update neither.
		peer.feed(rawNotification(packet.PropertyModified, append(scriptedItems(2, 1), value)...))
		// A property the type does not have, and a resource that is not attached.
		peer.feed(rawNotification(packet.PropertyModified, append(scriptedItems(11, 9), value)...))
		other := scriptedItems(11, 1)
		other[0] = data.MustCompose(uint32(8))
		peer.feed(rawNotification(packet.PropertyModified, append(other, value)...))
		if peer.isClosed() || !peer.quiet() || r.Value("label") != "a" {
			t.Fatalf("%s: a notification that concerns nothing held did something", name)
		}

		// What follows the value belongs to a later version and is not read.
		peer.feed(rawNotification(packet.PropertyModified, append(scriptedItems(11, 1), data.MustCompose("b"), value, value)...))
		if r.Value("label") != "b" || r.Age("label") != 11 || peer.isClosed() || !peer.quiet() {
			t.Fatalf("%s after the value: the label is %v at %d", name, r.Value("label"), r.Age("label"))
		}

		// Before the value it is a notification this version cannot read at all.
		peer, _ = scripted(t)
		broken := scriptedItems(11, 1)
		broken[3] = value
		peer.feed(rawNotification(packet.PropertyModified, append(broken, data.MustCompose("b"))...))
		if !peer.isClosed() {
			t.Fatalf("%s before the value did not close the connection", name)
		}
	}
}

func TestANotificationValuePastAParserLimitStillClosesTheConnection(t *testing.T) {
	peer, r := scripted(t)
	peer.c.parser.MaximumCollectionItems = 6
	peer.modified(11, 1, []any{"a", "b", "c", "d", "e", "f", "g"})
	if !peer.isClosed() || r.Value("label") != "a" {
		t.Fatal("a value past the collection limit did not close the connection")
	}
	peer, _ = scripted(t)
	peer.c.parser.MaximumAllocationSize = 16
	peer.modified(11, 0, data.MustTensor([]int{4, 2}, make([]float32, 8)))
	if !peer.isClosed() {
		t.Fatal("a tensor past the allocation limit did not close the connection")
	}
}

// ---- every request is answered ----------------------------------------------------------------

func TestEveryRequestIsAnswered(t *testing.T) {
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	id, err := c.ResourceID(ctx, "sys/greeter")
	must(t, err)
	_, err = c.Attach(ctx, id)
	must(t, err)

	// Without a value, with too few, and with ones that cannot be read.
	for action, sets := range map[uint8][][]any{
		packet.AttachResource:      {{}, {"x"}},
		packet.DetachResource:      {{}, {true}},
		packet.GetResourceIDByLink: {{}},
		packet.TypeDefByID:         {{}, {"x"}},
		packet.TypeDefByResourceID: {{}, {"x"}},
		packet.InvokeFunction:      {{}, {int64(id)}, {"x", uint16(0)}, {int64(id), "x"}, {int64(id), uint16(0), "x"}},
		packet.StaticCall:          {{}, {uint8(1)}, {"x", uint8(0)}},
		packet.SetProperty:         {{}, {int64(id)}, {int64(id), uint16(1)}, {"x", uint16(1), "v"}, {int64(id), "x", "v"}},
		packet.SetPropertyRegion:   {{}, {int64(id), uint16(1), nil, []uint32{0}}, {"x", uint16(1), nil, []uint32{0}, "v"}},
		packet.GetPropertyRegion:   {{}, {int64(id), uint16(1), []uint32{0}}, {"x", uint16(1), []uint32{0}, []uint32{1}}},
		packet.GetLeaseRegion:      {{}, {"x"}, {uint32(1), []uint32{0}}, {uint32(1), "x", []uint32{1}}},
		packet.Subscribe:           {{}, {int64(id)}, {"x", uint16(0)}, {int64(id), "x"}},
		packet.Unsubscribe:         {{}, {int64(id)}, {"x", uint16(0)}, {int64(id), "x"}},
		packet.KeepAlive:           {{}, {time.Now().UTC()}, {"x", uint32(0)}, {time.Now().UTC(), "x"}, {time.Now().UTC(), int8(-1)}},
	} {
		for _, args := range sets {
			_, err := c.Request(ctx, action, args...)
			var e *core.Error
			if !errors.As(err, &e) || e.Type != core.Management || e.Code != core.ParseError {
				t.Errorf("request 0x%02X with %v: %v", action, args, err)
			}
		}
	}
	// A value this version cannot decode is an argument that cannot be read.
	for _, action := range []uint8{packet.AttachResource, packet.InvokeFunction, packet.SetProperty, packet.KeepAlive} {
		answer := make(chan error, 1)
		p := &pending{done: make(chan reply, 1)}
		c.mu.Lock()
		callback := c.nextCallbackIDLocked()
		c.requests[callback] = p
		c.mu.Unlock()
		message, err := packet.ComposeRequest(action, callback, []byte{0x05})
		must(t, err)
		must(t, c.Send(message))
		go func() { answer <- (<-p.done).err }()
		select {
		case err := <-answer:
			var e *core.Error
			if !errors.As(err, &e) || e.Type != core.Management || e.Code != core.ParseError {
				t.Errorf("request 0x%02X with a value of a later version: %v", action, err)
			}
		case <-ctx.Done():
			t.Fatalf("request 0x%02X with a value of a later version was not answered", action)
		}
	}

	// A handler of the application that panics has not answered: the connection does.
	server := node.server.Connections()[0]
	c.OnRequest = func(*Connection, uint8, uint32, *data.ParsedTdu) { panic("no answer") }
	_, err = server.Request(ctx, packet.Query, "sys")
	var e *core.Error
	if !errors.As(err, &e) || e.Type != core.Exception || e.Code != core.RuntimeException || e.Message != "no answer" {
		t.Fatalf("a handler that panicked: %v", err)
	}
}

// ---- KeepAlive --------------------------------------------------------------------------------

func TestKeepAliveIsAnsweredWithTheTimeAndTheJitter(t *testing.T) {
	node := host(t, ServerConfig{})
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	server := node.server.Connections()[0]

	// Both ends answer: the node, and a client without a warehouse.
	for name, asker := range map[string]*Connection{"the node": c, "a client": server} {
		ask := func(interval uint32) (time.Time, int64) {
			t.Helper()
			before := time.Now().UTC().Add(-time.Millisecond)
			result, err := asker.Request(ctx, packet.KeepAlive, time.Now().UTC(), interval)
			must(t, err)
			values, isList := result.([]any)
			if !isList || len(values) != 2 {
				t.Fatalf("%s answered %#v", name, result)
			}
			at, isTime := values[0].(time.Time)
			if !isTime || at.Location() != time.UTC || at.Before(before) || at.After(time.Now().UTC().Add(time.Millisecond)) {
				t.Fatalf("%s answered the time %#v", name, values[0])
			}
			if reflect.ValueOf(values[1]).Kind() < reflect.Uint || reflect.ValueOf(values[1]).Kind() > reflect.Uint64 {
				t.Fatalf("%s answered the jitter %#v, which is not unsigned", name, values[1])
			}
			jitter, err := asInt(values[1])
			must(t, err)
			return at, jitter
		}
		// The first has nothing to compare with, whatever interval it states.
		if _, jitter := ask(5000); jitter != 0 {
			t.Fatalf("%s: the first keep-alive has jitter %d", name, jitter)
		}
		time.Sleep(60 * time.Millisecond)
		// On time: the interval is the time since the previous one.
		if _, jitter := ask(60); jitter > 250 {
			t.Fatalf("%s: a keep-alive on time has jitter %d", name, jitter)
		}
		time.Sleep(60 * time.Millisecond)
		// The difference is absolute: a sender that claims a longer interval than was seen ...
		if _, jitter := ask(1000); jitter < 700 || jitter > 940 {
			t.Fatalf("%s: 60 ms seen for 1000 stated gives jitter %d", name, jitter)
		}
		time.Sleep(300 * time.Millisecond)
		// ... and one that claims a shorter one.
		if _, jitter := ask(0); jitter < 300 || jitter > 600 {
			t.Fatalf("%s: 300 ms seen for 0 stated gives jitter %d", name, jitter)
		}
		// Items a later version appends are ignored.
		if _, err := asker.Request(ctx, packet.KeepAlive, time.Now().UTC(), uint32(0), "later"); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

// ---- permission denials -----------------------------------------------------------------------

func TestPermissionDenialsHaveTheCodesOfTheContract(t *testing.T) {
	node := host(t, ServerConfig{})
	// One the greeter does not refer to, so that nothing attaches it before it is asked for.
	must(t, node.warehouse.Put(context.Background(), "sys/third", newGreeter()))
	var denied atomic.Bool
	node.warehouse.RegisterPermissions(security.PermissionsFunc(func(_ any, _ *security.Session, action security.ActionType, _ any, _ any) security.Ruling {
		if !denied.Load() {
			return security.DontCare
		}
		switch action {
		case security.ActionAttach, security.ActionSetProperty, security.ActionExecute:
			return security.Denied
		}
		return security.DontCare
	}))
	ctx := timeout(t)
	c, err := Connect(ctx, node.tcp, Config{})
	must(t, err)
	defer c.Close()
	greeter, err := c.Get(ctx, "sys/greeter")
	must(t, err)
	other, err := c.ResourceID(ctx, "sys/third")
	must(t, err)
	denied.Store(true)

	check := func(what string, err error, kind core.ErrorType, code core.ExceptionCode) {
		t.Helper()
		var e *core.Error
		if !errors.As(err, &e) || e.Type != kind || e.Code != code {
			t.Errorf("%s was refused with %v", what, err)
		}
	}
	check("SetProperty", greeter.Set(ctx, "label", "x"), core.Exception, core.SetPropertyDenied)
	_, err = c.SetPropertyRegion(ctx, greeter.InstanceID(), 1, nil, []int{0}, data.MustTensor([]int{1}, []float32{1}))
	check("SetPropertyRegion", err, core.Exception, core.SetPropertyDenied)
	_, err = greeter.Invoke(ctx, "greet", "x")
	check("InvokeFunction", err, core.Management, core.InvokeDenied)
	_, err = c.Attach(ctx, other)
	check("AttachResource", err, core.Management, core.AttachDenied)
	if node.greeter.Label.Get() != "hello" || node.greeter.Visits.Get() != 0 {
		t.Fatal("a denied request was carried out")
	}
}
