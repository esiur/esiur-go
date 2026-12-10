package ep

import (
	"fmt"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/packet"
	"github.com/esiur/esiur-go/resource"
	"github.com/esiur/esiur-go/security"
)

// DefaultPort is the native EP port used when an endpoint omits its port.
const DefaultPort = 51018

// ParserConfig is the budget a node applies to what it receives. Each value is sent to the peer
// during the handshake, so the peer refuses to compose anything this node would reject. Zero
// disables a limit.
type ParserConfig struct {
	MaximumPacketSize          int
	MaximumAllocationSize      int
	MaximumCollectionItems     int
	MaximumTypeMetadataDepth   int
	MaximumEncryptedRecordSize int
}

// DefaultParserConfig returns the esiur-dotnet defaults.
func DefaultParserConfig() ParserConfig {
	return ParserConfig{
		MaximumPacketSize:          data.DefaultMaximumPayloadLength,
		MaximumAllocationSize:      data.DefaultMaximumAllocationSize,
		MaximumCollectionItems:     data.DefaultMaximumCollectionItems,
		MaximumTypeMetadataDepth:   data.DefaultMaximumTypeMetadataDepth,
		MaximumEncryptedRecordSize: data.DefaultMaximumPayloadLength + 1024,
	}
}

func (p ParserConfig) limits() data.Limits {
	return data.Limits{
		MaximumPayloadLength:     p.MaximumPacketSize,
		MaximumCollectionItems:   p.MaximumCollectionItems,
		MaximumAllocationSize:    p.MaximumAllocationSize,
		MaximumTypeMetadataDepth: p.MaximumTypeMetadataDepth,
	}
}

// Config configures a Connection. The zero value is an anonymous client with default limits.
type Config struct {
	// Registry holds the record and enum definitions used to encode and decode values.
	Registry *data.TypeRegistry
	// Parser is the receive budget; the zero value means DefaultParserConfig.
	Parser *ParserConfig
	Domain string
	// DenyAnonymous makes a responder refuse peers that do not authenticate.
	DenyAnonymous bool
	// AuthenticationTimeout is the longest the handshake may take; 0 means 30 seconds and a
	// negative value disables the deadline.
	AuthenticationTimeout time.Duration
	// Warehouse holds the resources this node serves to the peer (nil for a pure client). Its
	// authentication and encryption providers are used too.
	Warehouse *resource.Warehouse

	AuthenticationMode packet.AuthenticationMode
	EncryptionMode     packet.EncryptionMode
	// AuthenticationProvider is used by an initiator (or a responder whose warehouse lacks it).
	AuthenticationProvider security.AuthProvider
	// AuthenticationProtocol names the protocol an initiator asks for (default
	// "password-sha3-v1").
	AuthenticationProtocol string
	// Identity is what an initiator proves; ResponderIdentity the responder identity it
	// expects to be proved.
	Identity, ResponderIdentity string
	EncryptionProviders         []security.EncryptionProvider

	// MaximumTensorSize is the size in bytes up to which a tensor the peer sent without its
	// elements (a head) is loaded without being asked for. With the default of 0 nothing loads
	// by itself: the property reads as nil until RemoteResource.LoadTensor is called.
	MaximumTensorSize int64
	// TensorChunkSize is the target size in bytes of a chunk asked for while a tensor loads;
	// 0 means DefaultTensorChunkSize.
	TensorChunkSize int
	// TensorFetchWindow is the number of chunk requests a loading tensor keeps outstanding; 0
	// means DefaultTensorFetchWindow.
	TensorFetchWindow int
	// InlineTensorLimit, on a node, makes every tensor of more bytes than this travel as a head,
	// without its elements, whatever the peer allows. 0, the default, leaves the decision to
	// the limits the peer advertises.
	InlineTensorLimit int64
	// LeaseConfig bounds the tensors above the limits that travel as arguments and return
	// values, served by leases (docs/tensor-arguments.md).
	LeaseConfig
}

// LeaseConfig holds the settings of tensors above the limits as arguments and return values
// (docs/tensor-arguments.md, "Limits and memory bounds"). Each is local to the side that keeps
// it and none is sent. In a Config, 0 means the default of the document and a negative value
// means no bound (or, for a timeout, never); a connection reports and takes the values it
// applies, where 0 is no bound or never (see Connection.LeaseSettings).
type LeaseConfig struct {
	// MaximumArgumentLoad (node) bounds the bytes of the leased arguments loaded for the calls
	// in progress on a connection; 256 MiB by default.
	MaximumArgumentLoad int64
	// MaximumResultLoad (caller) bounds the bytes of the leased tensors of one result loaded by
	// default; 256 MiB by default.
	MaximumResultLoad int64
	// MaximumLeasedBytes (owner) bounds the bytes of the result leases held for a connection;
	// 256 MiB by default.
	MaximumLeasedBytes int64
	// MaximumLeases (owner) bounds the result leases held for a connection; 1024 by default.
	MaximumLeases int
	// LeaseIdleTimeout (owner) ends a result lease with no read and no call naming it for this
	// long, with LeaseEnded Timeout; 60 seconds by default.
	LeaseIdleTimeout time.Duration
	// MaximumPendingLeaseReads (owner) bounds the lease reads of a connection waiting behind the
	// sender guard; one more is answered RateLimitExceeded. 64 by default.
	MaximumPendingLeaseReads int
	// LeaseCopies (owner) says which tensors are copied when they are leased, so that every
	// read of a lease gives the bytes the tensor had when it was leased. The zero value is
	// LeaseCopiesResults: a result lease is copied, an argument lease is served by reference.
	LeaseCopies LeaseCopies
	// LeaseReadWindow (holder) is the number of lease reads outstanding on a connection, shared
	// by every load and handle read; 4 by default, and at least 1.
	LeaseReadWindow int
	// LeaseStallTimeout (holder) fails a lease read, or a call waiting for argument admission,
	// with no progress for this long, with Timeout; 30 seconds by default.
	LeaseStallTimeout time.Duration
}

// LeaseCopies says which tensors an owner copies when it leases them (docs/tensor-arguments.md,
// "LeaseCopies"). A lease is a snapshot: every read of it, until it ends, gives the bytes the
// tensor had when the lease was registered. The setting is local and is never sent.
type LeaseCopies uint8

const (
	// LeaseCopiesResults, the zero value and the default, copies a result lease when it is
	// registered and serves an argument lease by reference: the argument is the caller's own
	// tensor, and its lease ends with the call.
	LeaseCopiesResults LeaseCopies = iota
	// LeaseCopiesNone serves every lease by reference. It is a statement by the operator that no
	// function of this node returns a tensor that anything else can change; a leased tensor
	// that does change is read torn, and nothing detects it.
	LeaseCopiesNone
	// LeaseCopiesAll copies argument leases too.
	LeaseCopiesAll
)

// String is the setting as docs/tensor-arguments.md names it: Results, None or All.
func (l LeaseCopies) String() string {
	switch l {
	case LeaseCopiesResults:
		return "Results"
	case LeaseCopiesNone:
		return "None"
	case LeaseCopiesAll:
		return "All"
	}
	return "LeaseCopies(" + strconv.Itoa(int(l)) + ")"
}

// copies reports whether a lease is copied when it is registered: a result lease unless the
// setting is None, an argument lease only when it is All. A value that is none of the three
// copies as the default does; a connection takes such a value as LeaseCopiesResults.
func (l LeaseCopies) copies(result bool) bool {
	switch l {
	case LeaseCopiesNone:
		return false
	case LeaseCopiesAll:
		return true
	}
	return result
}

// LeaseSettings are the lease settings a connection applies: 0 is no bound, or never for a
// timeout, LeaseReadWindow is at least 1, and LeaseCopies is one of its three values (its zero
// value is LeaseCopiesResults here too).
type LeaseSettings struct {
	MaximumArgumentLoad      int64
	MaximumResultLoad        int64
	MaximumLeasedBytes       int64
	MaximumLeases            int
	LeaseIdleTimeout         time.Duration
	MaximumPendingLeaseReads int
	LeaseCopies              LeaseCopies
	LeaseReadWindow          int
	LeaseStallTimeout        time.Duration
}

const (
	// DefaultMaximumArgumentLoad is the default of LeaseConfig.MaximumArgumentLoad: 256 MiB.
	DefaultMaximumArgumentLoad = 256 * 1024 * 1024
	// DefaultMaximumResultLoad is the default of LeaseConfig.MaximumResultLoad: 256 MiB.
	DefaultMaximumResultLoad = 256 * 1024 * 1024
	// DefaultMaximumLeasedBytes is the default of LeaseConfig.MaximumLeasedBytes: 256 MiB.
	DefaultMaximumLeasedBytes = 256 * 1024 * 1024
	// DefaultMaximumLeases is the default of LeaseConfig.MaximumLeases.
	DefaultMaximumLeases = 1024
	// DefaultLeaseIdleTimeout is the default of LeaseConfig.LeaseIdleTimeout.
	DefaultLeaseIdleTimeout = 60 * time.Second
	// DefaultMaximumPendingLeaseReads is the default of LeaseConfig.MaximumPendingLeaseReads.
	DefaultMaximumPendingLeaseReads = 64
	// DefaultLeaseReadWindow is the default of LeaseConfig.LeaseReadWindow.
	DefaultLeaseReadWindow = 4
	// DefaultLeaseStallTimeout is the default of LeaseConfig.LeaseStallTimeout.
	DefaultLeaseStallTimeout = 30 * time.Second
)

// DefaultLeaseSettings are the settings of docs/tensor-arguments.md, "Limits and memory bounds".
func DefaultLeaseSettings() LeaseSettings {
	return LeaseConfig{}.settings()
}

// settings resolves a configuration: 0 is the default, a negative value no bound.
func (l LeaseConfig) settings() LeaseSettings {
	bytes := func(value, fallback int64) int64 {
		switch {
		case value == 0:
			return fallback
		case value < 0:
			return 0
		}
		return value
	}
	count := func(value, fallback int) int { return int(bytes(int64(value), int64(fallback))) }
	duration := func(value, fallback time.Duration) time.Duration {
		return time.Duration(bytes(int64(value), int64(fallback)))
	}
	window := l.LeaseReadWindow
	if window <= 0 {
		window = DefaultLeaseReadWindow
	}
	return LeaseSettings{
		MaximumArgumentLoad:      bytes(l.MaximumArgumentLoad, DefaultMaximumArgumentLoad),
		MaximumResultLoad:        bytes(l.MaximumResultLoad, DefaultMaximumResultLoad),
		MaximumLeasedBytes:       bytes(l.MaximumLeasedBytes, DefaultMaximumLeasedBytes),
		MaximumLeases:            count(l.MaximumLeases, DefaultMaximumLeases),
		LeaseIdleTimeout:         duration(l.LeaseIdleTimeout, DefaultLeaseIdleTimeout),
		MaximumPendingLeaseReads: count(l.MaximumPendingLeaseReads, DefaultMaximumPendingLeaseReads),
		LeaseCopies:              l.LeaseCopies,
		LeaseReadWindow:          window,
		LeaseStallTimeout:        duration(l.LeaseStallTimeout, DefaultLeaseStallTimeout),
	}.normalized()
}

// normalized keeps settings within what they can mean: no negative bound, a window of at least 1,
// and LeaseCopiesResults for a LeaseCopies that is none of the three.
func (s LeaseSettings) normalized() LeaseSettings {
	if s.MaximumArgumentLoad < 0 {
		s.MaximumArgumentLoad = 0
	}
	if s.MaximumResultLoad < 0 {
		s.MaximumResultLoad = 0
	}
	if s.MaximumLeasedBytes < 0 {
		s.MaximumLeasedBytes = 0
	}
	if s.MaximumLeases < 0 {
		s.MaximumLeases = 0
	}
	if s.LeaseIdleTimeout < 0 {
		s.LeaseIdleTimeout = 0
	}
	if s.MaximumPendingLeaseReads < 0 {
		s.MaximumPendingLeaseReads = 0
	}
	if s.LeaseCopies > LeaseCopiesAll {
		s.LeaseCopies = LeaseCopiesResults
	}
	if s.LeaseReadWindow < 1 {
		s.LeaseReadWindow = 1
	}
	if s.LeaseStallTimeout < 0 {
		s.LeaseStallTimeout = 0
	}
	return s
}

const (
	// DefaultTensorChunkSize is the target size of a chunk of a loading tensor: 1 MiB.
	DefaultTensorChunkSize = 1024 * 1024
	// DefaultTensorFetchWindow is the number of chunk requests of one loading tensor that are
	// outstanding at a time.
	DefaultTensorFetchWindow = 4
)

// NormalizeEndpoint validates an endpoint and adds DefaultPort when it has no port. Explicit
// ports are kept; http(s) URLs are returned unchanged.
func NormalizeEndpoint(value string) (string, error) {
	u, err := url.Parse(value)
	if err != nil || u.Scheme == "" || u.Hostname() == "" {
		return "", fmt.Errorf("esiur: invalid EP endpoint: %s", value)
	}
	if u.Scheme == "http" || u.Scheme == "https" {
		return value, nil
	}
	if u.Port() == "" {
		u.Host = u.Host + ":" + strconv.Itoa(DefaultPort)
		return u.String(), nil
	}
	if p, err := strconv.Atoi(u.Port()); err != nil || p <= 0 || p > 65535 {
		return "", fmt.Errorf("esiur: EP endpoint ports must be from 1 through 65535: %s", value)
	}
	return value, nil
}

// WebSocketURL is the ws/wss form of an ep/eps endpoint; other schemes are unchanged.
func WebSocketURL(value string) string {
	switch {
	case strings.HasPrefix(value, "ep://"):
		return "ws://" + value[len("ep://"):]
	case strings.HasPrefix(value, "eps://"):
		return "wss://" + value[len("eps://"):]
	}
	return value
}
