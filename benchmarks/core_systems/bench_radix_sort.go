package main

import "fmt"

const (
	nKeys   = 2000000
	seedU32 = uint32(2654435769)
)

func fillXorshift32(arr []uint32, seed uint32) {
	state := seed
	for i := 0; i < len(arr); i++ {
		state ^= state << 13
		state ^= state >> 17
		state ^= state << 5
		arr[i] = state
	}
}

func radixPass(src []uint32, dst []uint32, counts *[256]uint32, shift uint32) {
	clear(counts[:])
	for i := 0; i < len(src); i++ {
		bucket := (src[i] >> shift) & 255
		counts[bucket]++
	}
	var total uint32
	for b := 0; b < 256; b++ {
		c := counts[b]
		counts[b] = total
		total += c
	}
	for i := 0; i < len(src); i++ {
		v := src[i]
		bucket := (v >> shift) & 255
		pos := counts[bucket]
		counts[bucket] = pos + 1
		dst[pos] = v
	}
}

func verifySorted(arr []uint32) int64 {
	var ok int64 = 1
	var prev uint32
	for i := 0; i < len(arr); i++ {
		cur := arr[i]
		if i > 0 && cur < prev {
			ok = 0
		}
		prev = cur
	}
	return ok
}

func weightedChecksum(arr []uint32) int64 {
	var acc uint64
	for i := 0; i < len(arr); i++ {
		acc += uint64(i+1) * uint64(arr[i])
	}
	return int64(acc)
}

func main() {
	src := make([]uint32, nKeys)
	dst := make([]uint32, nKeys)
	var counts [256]uint32

	fillXorshift32(src, seedU32)

	radixPass(src, dst, &counts, 0)
	radixPass(dst, src, &counts, 8)
	radixPass(src, dst, &counts, 16)
	radixPass(dst, src, &counts, 24)

	sorted := verifySorted(src)
	checksum := weightedChecksum(src)

	fmt.Printf("sorted=%d\n%d\n", sorted, checksum)
}
