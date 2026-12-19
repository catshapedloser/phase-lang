package main

import (
	"fmt"
	"time"
)

const (
	numKeys = 2000000
	buckets = 256
)

func fillXorshift32(arr []uint32, seed uint32) {
	x := seed
	for i := 0; i < numKeys; i++ {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		arr[i] = x
	}
}

func radixPass(src []uint32, dst []uint32, counts *[buckets]uint32, shift uint32) {
	for b := 0; b < buckets; b++ {
		counts[b] = 0
	}
	for i := 0; i < numKeys; i++ {
		counts[(src[i]>>shift)&0xff]++
	}
	var total uint32
	for b := 0; b < buckets; b++ {
		c := counts[b]
		counts[b] = total
		total += c
	}
	for i := 0; i < numKeys; i++ {
		v := src[i]
		bucket := (v >> shift) & 0xff
		pos := counts[bucket]
		counts[bucket] = pos + 1
		dst[pos] = v
	}
}

func verifySorted(arr []uint32) int {
	ok := 1
	prev := arr[0]
	for i := 1; i < numKeys; i++ {
		cur := arr[i]
		if cur < prev {
			ok = 0
		}
		prev = cur
	}
	return ok
}

func computeChecksum(arr []uint32) int64 {
	var chk int64
	for i := 0; i < numKeys; i += 1000 {
		chk = (chk*31 + int64(arr[i])) & 0x7fffffff
	}
	chk = (chk*31 + int64(arr[0])) & 0x7fffffff
	chk = (chk*31 + int64(arr[numKeys-1])) & 0x7fffffff
	return chk
}

func main() {
	src := make([]uint32, numKeys)
	dst := make([]uint32, numKeys)
	var counts [buckets]uint32

	fillXorshift32(src, 0x12345678)

	t0 := time.Now()
	radixPass(src, dst, &counts, 0)
	radixPass(dst, src, &counts, 8)
	radixPass(src, dst, &counts, 16)
	radixPass(dst, src, &counts, 24)
	ms := float64(time.Since(t0).Nanoseconds()) / 1e6

	sorted := verifySorted(src)
	chk := computeChecksum(src)
	fmt.Printf("checksum=%d sorted=%d ms=%.3f\n", chk, sorted, ms)
}
