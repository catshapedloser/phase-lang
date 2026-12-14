pub fn nested_region_early_return(flag: bool) -> f64 {
  let outer_t = tensor<f64>[8](2.0)
  region r1 {
    let buf1 = alloc<f64>(256) in r1
    buf1[0] = outer_t[0] + 3.0
    region r2 {
      let inner_t = tensor<f64>[16](4.0)
      let dup_t = dup(inner_t)
      if flag {
        return buf1[0] + dup_t[0]
      }
    }
    buf1[0]
  }
}

pub fn loop_region_break_continue() -> i64 {
  let mut acc: i64 = 0
  for i in 0..10 {
    region step_r {
      let tmp = alloc<i64>(128) in step_r
      let t_heap = tensor<i64>[4](i)
      tmp[0] = t_heap[0]
      if i == 2 {
        continue
      }
      if i == 6 {
        break
      }
      acc += tmp[0]
    }
  }
  acc
}

pub qkernel vqe_ansatz(theta: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  h(&mut q[0])
  rz(&mut q[0], theta)
  cnot(&mut q[0], &mut q[1])
  h(&mut q[0])
  h(&mut q[1])
  measure_all(q)
}

pub fn estimate_zz(theta: f64, shots: usize) -> f64
  requires shots > 0
{
  let sum = par reduce(+, 0.0) for _s in 0..shots {
    let bits = vqe_ansatz(theta)
    if bits[0] == bits[1] { 1.0 } else { -1.0 }
  }
  sum / (shots as f64)
}

pub fn main() {
  let r_ret = nested_region_early_return(true)
  assert r_ret == 9.0
  let r_fall = nested_region_early_return(false)
  assert r_fall == 5.0

  // Sum of 0 + 1 + 3 + 4 + 5 = 13 (skipped 2 via continue, stopped at 6 via break)
  let l_sum = loop_region_break_continue()
  assert l_sum == 13

  let theta = 1.0
  let est = estimate_zz(theta, 2000usize)
  let exact = cos(theta)
  let err = abs(est - exact)
  assert err < 0.08

  print_f64(r_ret)
  print_i64(l_sum)
  print_f64(est)
}
