// Command client calls sys/model on a node (by default the one examples/infer/server runs):
//
//	go run ./examples/infer/client [ws://127.0.0.1:51018]
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/esiur/esiur-go/data"
	"github.com/esiur/esiur-go/ep"
)

func main() {
	url := "ws://127.0.0.1:51018"
	if len(os.Args) > 1 {
		url = os.Args[1]
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	conn, err := ep.Connect(ctx, url, ep.Config{})
	if err != nil {
		log.Fatal(err)
	}
	defer conn.Close()

	model, err := conn.Get(ctx, "sys/model")
	if err != nil {
		log.Fatal(err)
	}

	// Two sentences of up to four tokens, and one 8x8 image for each.
	inputIDs := data.MustTensor([]int{2, 4}, []int64{101, 7592, 2088, 102, 101, 7592, 102, 0})
	attentionMask := data.MustTensor([]int{2, 4}, []int64{1, 1, 1, 1, 1, 1, 1, 0})
	pixels := make([]float32, 2*3*8*8)
	for i := range pixels {
		pixels[i] = 0.5
	}
	pixelValues := data.MustTensor([]int{2, 3, 8, 8}, pixels)

	// Each tensor is an argument of its own, so one too large for a packet is leased by itself.
	result, err := model.Invoke(ctx, "infer", inputIDs, attentionMask, pixelValues)
	if err != nil {
		log.Fatal(err)
	}
	logits, ok := result.(*data.Tensor[float32])
	if !ok {
		log.Fatalf("infer returned %T", result)
	}
	fmt.Println("shape", logits.Shape)
	fmt.Println("logits", logits.Data)
}
