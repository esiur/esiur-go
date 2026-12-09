// Command server hosts sys/model, a function of several tensors, on ws://127.0.0.1:51018; -ws
// changes the address:
//
//	go run ./examples/infer/server
//
// The other Esiur libraries have the same example, and any of their clients can call this node.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"os"
	"os/signal"
	"slices"

	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/ep"
	"github.com/esiur/esiur-go/resource"
)

const classes = 2

// Model is the hosted resource.
type Model struct {
	resource.Base
}

// FunctionTypes declares the shapes of Infer: a call with another element type or shape is
// refused before the function runs.
func (*Model) FunctionTypes() map[string]resource.Signature {
	tokens := data.T.Tensor(data.T.I64, data.Free, data.Free)
	images := data.T.Tensor(data.T.F32, data.Free, 3, data.Free, data.Free)
	return map[string]resource.Signature{"Infer": {
		Returns:   data.T.Tensor(data.T.F32, data.Free, classes),
		Arguments: []data.Tru{tokens, tokens, images},
	}}
}

// Infer is exported as "infer".
func (*Model) Infer(inputIDs, attentionMask *data.Tensor[int64], pixelValues *data.Tensor[float32]) (*data.Tensor[float32], error) {
	batch, sequence := inputIDs.Shape[0], inputIDs.Shape[1]

	// The declarations say nothing about how the arguments relate to each other.
	if !slices.Equal(attentionMask.Shape, inputIDs.Shape) || pixelValues.Shape[0] != batch {
		return nil, errors.New("the arguments differ in batch or sequence size")
	}

	// A real model runs here. This one scores a row by the mean of its unmasked ids and the mean
	// of its pixels.
	logits := make([]float32, 0, batch*classes)
	for row := range batch {
		var ids []float32
		for i := row * sequence; i < (row+1)*sequence; i++ {
			if attentionMask.Data[i] != 0 {
				ids = append(ids, float32(inputIDs.Data[i]))
			}
		}
		size := len(pixelValues.Data) / batch
		logits = append(logits, mean(ids), mean(pixelValues.Data[row*size:(row+1)*size]))
	}
	return data.NewTensor([]int{batch, classes}, logits)
}

func mean(values []float32) (sum float32) {
	if len(values) == 0 {
		return 0
	}
	for _, value := range values {
		sum += value
	}
	return sum / float32(len(values))
}

func main() {
	addr := flag.String("ws", "127.0.0.1:51018", "WebSocket listen address")
	flag.Parse()
	ctx := context.Background()
	w := resource.NewWarehouse(nil)
	if err := w.Put(ctx, "sys", resource.NewMemoryStore()); err != nil {
		log.Fatal(err)
	}
	if err := w.Put(ctx, "sys/model", &Model{}); err != nil {
		log.Fatal(err)
	}
	if err := w.Open(ctx); err != nil {
		log.Fatal(err)
	}
	server := ep.NewServer(w, ep.ServerConfig{})
	if _, err := server.ListenWebSocket(*addr); err != nil {
		log.Fatal(err)
	}
	log.Printf("serving sys/model on ws://%s; press Ctrl+C to stop", *addr)

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt)
	<-stop
	server.Close()
}
