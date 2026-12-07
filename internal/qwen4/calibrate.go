package qwen4

import (
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/kfd"
	"sort"
	"time"
)

func (g *GPU) Calibrate() (map[string]float64, error) {
	const bytes = 1 << 30
	groups := g.groups * 16
	src, err := g.d.Alloc(bytes, kfd.VRAM)
	if err != nil {
		return nil, err
	}
	dst, err := g.d.Alloc(uint64(groups*256*4), kfd.VRAM)
	if err != nil {
		return nil, err
	}
	// Initialize all read pages from a CPU-written stream, outside the timed interval.
	init, err := g.d.Alloc(1<<20, kfd.GTT)
	if err != nil {
		return nil, err
	}
	for i := range init.Bytes() {
		init.Bytes()[i] = byte(i*31 + i/257)
	}
	for off := uint64(0); off < bytes; off += init.Size {
		if err = g.copy(init.VA, src.VA+off, init.Size); err != nil {
			return nil, err
		}
	}
	measure := func(fn func() error) (float64, error) {
		if err := fn(); err != nil {
			return 0, err
		}
		samples := make([]float64, 5)
		for i := range samples {
			start := time.Now()
			if err := fn(); err != nil {
				return 0, err
			}
			samples[i] = time.Since(start).Seconds()
		}
		sort.Float64s(samples)
		return samples[2], nil
	}
	res := map[string]float64{}
	arg := struct {
		Src, Dst uint64
		N        int32
	}{src.VA, dst.VA, bytes / 16}
	// Small and large working sets favor different grid sizes. Use the
	// highest median from these independent sustained read measurements.
	for _, sample := range []struct {
		size int32
		key  string
	}{
		{256 << 20, "HBM_read_256MiB_GB_s"}, {1 << 30, "HBM_read_1024MiB_GB_s"},
	} {
		arg.N = sample.size / 16
		for _, grid := range []uint32{2 * g.groups, 8 * g.groups, groups} {
			wall, err := measure(func() error { return dispatch(g, g.bandwidth, grid, &arg) })
			if err != nil {
				return nil, err
			}
			res[sample.key] = max(res[sample.key], float64(sample.size)/1e9/wall)
		}
		res["HBM_read_GB_s"] = max(res["HBM_read_GB_s"], res[sample.key])
	}
	// Measure both directions through the same GTT and VRAM mappings as inference.
	host, err := g.d.Alloc(32<<20, kfd.GTT)
	if err != nil {
		return nil, err
	}
	for i := 0; i < len(host.Bytes()); i += 4096 {
		host.Bytes()[i] = byte(i >> 12)
	}
	for _, transfer := range []struct {
		name     string
		src, dst uint64
	}{
		{"PCIe_H2D_GB_s", host.VA, src.VA}, {"PCIe_D2H_GB_s", src.VA, host.VA},
	} {
		seconds, err := measure(func() error { return g.copy(transfer.src, transfer.dst, host.Size) })
		if err != nil {
			return nil, err
		}
		res[transfer.name] = float64(host.Size) / 1e9 / seconds
	}
	for i, key := range []string{"INT8_TOP_s", "FP16_TFLOP_s", "FP32_TFLOP_s"} {
		p := struct {
			Out          uint64
			Kind, Rounds int32
		}{dst.VA, int32(i), 4096}
		wall, err := measure(func() error { return dispatch(g, g.peak, groups, &p) })
		if err != nil {
			return nil, err
		}
		res[key] = float64(groups) * 256 * 4096 * 8 * float64(int(8)>>uint(i)) / 1e12 / wall
	}
	return res, nil
}
