package data

import (
	"math/rand"
	"reflect"
	"testing"
)

// splitBoxReference is the recursive planner PlanBoxChunks was before it became NewBoxChunks
// collected: the iterator must give its chunks, in its order.
func splitBoxReference(offset, size []int, dimension int, maximumElements int64, chunks *[]TensorBox) {
	add := func() {
		*chunks = append(*chunks, TensorBox{append([]int{}, offset...), append([]int{}, size...)})
	}
	elements := int64(1)
	for _, extent := range size {
		elements *= int64(extent)
	}
	if elements <= maximumElements || dimension == len(size) {
		add()
		return
	}
	row := int64(1)
	for _, extent := range size[dimension+1:] {
		row *= int64(extent)
	}
	start, extentHere := offset[dimension], size[dimension]
	if row <= maximumElements {
		rows := extentHere
		if maximumElements/row < int64(extentHere) {
			rows = int(maximumElements / row)
		}
		for done := 0; done < extentHere; done += rows {
			offset[dimension] = start + done
			size[dimension] = min(rows, extentHere-done)
			add()
		}
	} else {
		size[dimension] = 1
		for k := 0; k < extentHere; k++ {
			offset[dimension] = start + k
			splitBoxReference(offset, size, dimension+1, maximumElements, chunks)
		}
	}
	offset[dimension], size[dimension] = start, extentHere
}

func TestBoxChunksMatchTheRecursivePlan(t *testing.T) {
	random := rand.New(rand.NewSource(7))
	for trial := 0; trial < 2000; trial++ {
		rank := random.Intn(5)
		offset, size := make([]int, rank), make([]int, rank)
		for d := range size {
			offset[d] = random.Intn(4)
			size[d] = 1 + random.Intn(6)
		}
		elementSize := []int{1, 2, 4, 8, 16}[random.Intn(5)]
		maximumBytes := int64(random.Intn(300))
		maximumElements := max(maximumBytes/int64(elementSize), 1)
		want := []TensorBox{}
		splitBoxReference(append([]int{}, offset...), append([]int{}, size...), 0, maximumElements, &want)
		if got := PlanBoxChunks(offset, size, elementSize, maximumBytes); !reflect.DeepEqual(got, want) {
			t.Fatalf("%v+%v of %d-byte elements in %d bytes: planned %v, want %v",
				offset, size, elementSize, maximumBytes, got, want)
		}
	}
}

func TestBoxChunksOfAnEmptyBox(t *testing.T) {
	for _, chunks := range []*BoxChunks{
		NewBoxChunks([]int{0, 0}, []int{3, 0}, 4, 64),
		NewBoxChunks([]int{0}, []int{3, 4}, 4, 64),
		NewBoxChunks([]int{0}, []int{3}, 0, 64),
		nil,
	} {
		if !chunks.Done() {
			t.Fatal("an empty box has chunks")
		}
		if _, ok := chunks.Next(); ok {
			t.Fatal("an empty box gave a chunk")
		}
	}
}

// A box of 2^28 one-element chunks starts at once and gives its first and next chunks without
// cutting the rest: what it holds is one index per dimension.
func TestBoxChunksAreCutOnlyWhenAsked(t *testing.T) {
	chunks := NewBoxChunks([]int{0, 0}, []int{1 << 14, 1 << 14}, 4, 4)
	if chunks.dimension != 1 || chunks.rows != 1 || len(chunks.at) != 2 {
		t.Fatalf("cut along %d in slabs of %d", chunks.dimension, chunks.rows)
	}
	want := []TensorBox{
		{[]int{0, 0}, []int{1, 1}}, {[]int{0, 1}, []int{1, 1}}, {[]int{0, 2}, []int{1, 1}},
	}
	for _, w := range want {
		if got, ok := chunks.Next(); !ok || !reflect.DeepEqual(got, w) {
			t.Fatalf("gave %v, want %v", got, w)
		}
	}
	chunks.at = []int{1<<14 - 1, 1<<14 - 1}
	if got, ok := chunks.Next(); !ok || !reflect.DeepEqual(got, TensorBox{[]int{1<<14 - 1, 1<<14 - 1}, []int{1, 1}}) {
		t.Fatalf("the last chunk is %v", got)
	}
	if !chunks.Done() {
		t.Fatal("chunks are left after the last one")
	}
}
