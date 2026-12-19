package main

import (
	"encoding/binary"
	"fmt"
	"sort"
	"time"
)

const magic uint32 = 0x43525050
const ver uint16 = 1

func fnv1a64(p []byte) uint64 {
	var h uint64 = 14695981039346656037
	for _, b := range p {
		h ^= uint64(b)
		h *= 1099511628211
	}
	return h
}

func hdrCRC32(p []byte) uint32 {
	var x uint32 = 0x811c9dc5
	for i := 0; i < 20; i++ {
		x ^= uint32(p[i])
		x *= 0x01000193
	}
	return x
}

func splitmix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

type vnode struct {
	k uint64
	s uint32
}

func main() {
	const N uint32 = 500000
	ring := make([]vnode, 0, 512)
	for s := uint32(0); s < 64; s++ {
		for v := uint32(0); v < 8; v++ {
			ring = append(ring, vnode{k: splitmix64((uint64(s) << 32) | uint64(v)), s: s})
		}
	}
	sort.Slice(ring, func(i, j int) bool { return ring[i].k < ring[j].k })

	var wire [64]byte
	var payload [32]byte
	var q [1024]uint64
	head, tail := 0, 0
	var fold uint64

	t0 := time.Now()
	for i := uint32(0); i < N; i++ {
		for b := uint32(0); b < 32; b++ {
			payload[b] = byte((i + b*17) & 0xFF)
		}
		ph := fnv1a64(payload[:])
		binary.LittleEndian.PutUint32(wire[0:4], magic)
		binary.LittleEndian.PutUint16(wire[4:6], ver)
		binary.LittleEndian.PutUint16(wire[6:8], uint16(i&0xFFFF))
		binary.LittleEndian.PutUint32(wire[8:12], 1)
		binary.LittleEndian.PutUint32(wire[12:16], i)
		binary.LittleEndian.PutUint32(wire[16:20], 32)
		binary.LittleEndian.PutUint32(wire[20:24], hdrCRC32(wire[:]))
		binary.LittleEndian.PutUint64(wire[24:32], ph)
		copy(wire[32:64], payload[:])

		rm := binary.LittleEndian.Uint32(wire[0:4])
		rplen := binary.LittleEndian.Uint32(wire[16:20])
		rcrc := binary.LittleEndian.Uint32(wire[20:24])
		rph := binary.LittleEndian.Uint64(wire[24:32])
		if rm != magic || rcrc != hdrCRC32(wire[:]) || fnv1a64(wire[32:32+rplen]) != rph {
			panic("verify failed")
		}
		lo, hi := 0, len(ring)
		for lo < hi {
			mid := lo + (hi-lo)/2
			if ring[mid].k < rph {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		if lo == len(ring) {
			lo = 0
		}
		q[head&1023] = rph ^ uint64(ring[lo].s)
		head++
		fold ^= q[tail&1023]
		tail++
	}
	ms := float64(time.Since(t0).Nanoseconds()) / 1e6
	fmt.Printf("lang=Go ms=%.3f checksum=0x%016x frames=%d\n", ms, fold, N)
}
