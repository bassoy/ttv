/*
 *   Copyright (C) 2019 Cem Bassoy (cem.bassoy@gmail.com)
 *
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU Lesser General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <cstddef>
#include <stdexcept>
#include <cassert>
#include <numeric>
#include <algorithm>
#include <thread>
#include <iostream>
#include <utility>
#include <fstream>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

#include "matrix_times_vector.h"
#include "workload_computation.h"
#include "tags.h"
#include "cases.h"
#include "strides.h"
#include "index.h"

// omp.h comes first: blis.h of AOCL includes it inside extern "C", which GCC 15 rejects
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_OPENBLAS
#include <cblas.h>
#endif

#ifdef USE_MKL
#include <mkl.h>
#include <mkl_cblas.h>
#endif

#ifdef USE_BLIS
#include <blis.h>
#include <cblas.h>
#endif

namespace tlib::ttv::detail{

/** \brief Returns the number of physical cores that the process may use
 *
 * With OMP_PROC_BIND the OpenMP runtime binds the main thread to its place, libgomp even before main.
 * The mask of the main thread then shows one place only, so the CPUs come from all places if there are any.
 */
static inline unsigned get_number_cores()
{
    auto cpus = std::set<int>{};
    for(int p = 0; p < omp_get_num_places(); ++p){
        auto ids = std::vector<int>(std::size_t(omp_get_place_num_procs(p)));
        omp_get_place_proc_ids(p, ids.data());
        cpus.insert(ids.begin(), ids.end());
    }
#ifdef __linux__
    auto mask = cpu_set_t{};
    CPU_ZERO(&mask);
    if(cpus.empty() && sched_getaffinity(0, sizeof(mask), &mask) == 0)
        for(int i = 0; i < CPU_SETSIZE; ++i)
            if(CPU_ISSET(i, &mask))
                cpus.insert(i);
#endif

    auto cores = std::set<std::pair<int,int>>{};
    for(auto i : cpus){
        auto const dir = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/";
        auto package = std::ifstream(dir + "physical_package_id");
        auto core    = std::ifstream(dir + "core_id");
        int p = 0, c = 0;
        if(package >> p && core >> c)
            cores.insert({p, c});
    }

    if(!cores.empty())
        return unsigned(cores.size());
    if(!cpus.empty())
        return unsigned(cpus.size());
    return std::max(1u, std::thread::hardware_concurrency());
}

template<class size_t>
inline void set_blas_threads(size_t num)
{
#ifdef USE_OPENBLAS
	// OpenBLAS built with OpenMP (openblas_get_parallel() == 2) takes its threads from the OpenMP threads of the
	// calling thread and overrides openblas_set_num_threads with them, so both are set.
	openblas_set_num_threads(num);
#ifdef _OPENMP
	if(openblas_get_parallel() == 2)
		omp_set_num_threads(int(num));
#endif
#elif defined USE_MKL
	mkl_set_num_threads(num);
#elif defined USE_BLIS
  bli_thread_set_num_threads(num);
#endif
}


inline int get_blas_threads()
{
#ifdef USE_OPENBLAS
#ifdef _OPENMP
    if(openblas_get_parallel() == 2)
        return omp_get_max_threads();
#endif
    return openblas_get_num_threads();
#elif defined USE_MKL
    return mkl_get_max_threads();
#elif defined USE_BLIS
    return bli_thread_get_num_threads();
#else
    return 1;
#endif
}

inline void set_blas_threads_max()
{
    static const unsigned cores = get_number_cores();
    set_blas_threads(cores); 
}

inline void set_blas_threads_min()
{
    set_blas_threads(1);
}


template<class size_t>
inline void set_omp_threads(size_t num)
{
#ifdef _OPENMP
  omp_set_num_threads(num);
#endif
}

/** \brief Sets the BLAS threads of a loop thread, MKL and BLIS restore the previous thread-local value at destruction
 *
 * OpenBLAS with pthreads keeps one global value, which every variant sets again before its first call. OpenBLAS
 * with OpenMP keeps it in the OpenMP threads of the loop thread, which end with the parallel region.
*/
class inner_blas_threads
{
public:
  explicit inner_blas_threads(unsigned num)
  {
#ifdef USE_MKL
    previous_ = mkl_set_num_threads_local(int(num));
#elif defined USE_BLIS
    previous_ = get_blas_threads();
    set_blas_threads(num);
#else
    set_blas_threads(num);
#endif
  }

  ~inner_blas_threads()
  {
#ifdef USE_MKL
    mkl_set_num_threads_local(previous_);
#elif defined USE_BLIS
    if(previous_ > 0)
      set_blas_threads(previous_);
#endif
  }

  inner_blas_threads(inner_blas_threads const&) = delete;
  inner_blas_threads& operator=(inner_blas_threads const&) = delete;

private:
  [[maybe_unused]] int previous_ = 0;
};

struct thread_split { unsigned loop_threads; unsigned blas_threads; };

/** \brief Splits the cores into loop threads and BLAS threads whose product does not exceed the cores
 *
 * \param loop_threads number of loop threads, 0 picks min(iterations, cores)
 * \param iterations number of independent loop iterations
*/
inline thread_split split_threads(unsigned loop_threads, std::size_t iterations)
{
  static const unsigned cores = get_number_cores();
  if(loop_threads == 0u)
    loop_threads = unsigned(std::min<std::size_t>(iterations, cores));
  loop_threads = std::clamp(loop_threads, 1u, cores);
  return {loop_threads, std::max(1u, cores/loop_threads)};
}

/** \brief Enables nested parallelism with at least levels active levels and disables MKL dynamic threads until destruction */
class nested_parallelism
{
public:
  explicit nested_parallelism(int levels = 2)
  {
#ifdef _OPENMP
    levels_ = omp_get_max_active_levels();
    omp_set_max_active_levels(std::max(levels_, levels));
#endif
#ifdef USE_MKL
    dynamic_ = mkl_get_dynamic();
    mkl_set_dynamic(0);
#endif
  }

  ~nested_parallelism()
  {
#ifdef _OPENMP
    omp_set_max_active_levels(levels_);
#endif
#ifdef USE_MKL
    mkl_set_dynamic(dynamic_);
#endif
  }

  nested_parallelism(nested_parallelism const&) = delete;
  nested_parallelism& operator=(nested_parallelism const&) = delete;

private:
  [[maybe_unused]] int levels_  = 1;
  [[maybe_unused]] int dynamic_ = 1;
};





template<class size_t>
inline unsigned compute_inverse_pia_m(size_t const*const pia, size_t const*const pic,  unsigned const p, unsigned const m)
{
  unsigned k = 0u;
	for(; k<p; ++k)
		if(pia[k] == m)
			break;
	assert(k != p);
	auto const inv_pia_m = k+1; // pia^{-1}(m)
	assert(pia[inv_pia_m-1]==m);

	for(auto i = 0u; i <(inv_pia_m-1); ++i)
		if(   (pia[i]>m && (pic[i]+1)!=pia[i]) || (pia[i]<m && pic[i]!=pia[i])   )
			throw std::runtime_error("Error in tlib::detail::compute_inverse_pia_m: beginning of layout tuples of both tensors are not correct.");

	for(auto i = (inv_pia_m-1); i < (p-1); ++i)
		if( (pia[i+1]>m && (pic[i]+1)!=pia[i+1]) || (pia[i+1]<m && (pic[i])!=pia[i+1])  )
			throw std::runtime_error("Error in tlib::detail::compute_inverse_pia_m: end of layout tuples of both tensors are not correct.");


	return inv_pia_m;
}


template<class size_t>
inline auto compute_ninvpia(size_t const*const na, size_t const*const pia, unsigned invpia_m)
{
    assert(invpia_m>0u);
    size_t nn = 1ul;
    for(auto r = 0u; r<(invpia_m-1); ++r){
        nn *= na[pia[r]-1];
    }
	return nn;
}

/* @brief Computes number of elements between modes start and finish
 *
 *
 * nn = n_{\pi_{start}} * n_{\pi_{start+1}} * ... * n_{\pi_{finish}}
 *
 * \param n dimension tuple
 * \param pi layout tuple
 * \param start starting mode (one-based)
 * \param finish end mode (one-based)
*/

template<class size_t>
inline auto product(size_t const*const n, size_t const*const pi, unsigned start, unsigned finish)
{

    size_t nn = 1;
    for(unsigned r = start-1; r<(finish-1); ++r){
        nn *= n[pi[r]-1];
    }

    return nn;
}



/* @brief Kernel of the gemv calls: BLAS or the simple loops of matrix_times_vector.h */
enum class kernel { blas, own };

/* @brief How the loop over the gemv calls runs */
enum class schedule { sequential, loop, taskloop, task };

/* @brief Where T = loop_threads * blas_threads < cores threads run
 *
 * spread  over all cores, so T threads may use several sockets and all their caches
 * compact on the first cores of the places, so T threads up to the cores of one socket stay on it
 */
enum class placement { spread, compact };

/* @brief Thread split, schedule and placement of a parallel ttv
 *
 * loop_threads * blas_threads must not exceed the cores.
 * collapse = false parallelizes only the outer modes after m, the inner modes run inside each iteration.
 */
struct config
{
  unsigned  loop_threads = 1u;
  unsigned  blas_threads = 1u;
  schedule  sched        = schedule::sequential;
  bool      collapse     = true;
  placement place        = placement::spread;
};


/* @brief Decides the case once and describes the work as outer * inner gemv calls
 *
 * Cases 1 to 7 need one call over the whole tensor.
 * Cases 6 and 7 can split it into chunks calls over the nn = n_1 * ... * n_p / n_m rows of the matrix.
 * Chunk i covers [i*nn/chunks, (i+1)*nn/chunks), so the chunks differ by at most one row.
 * In case 8 the first fused_modes modes of the layout form the rows of the gemv matrix.
 * 1 gives slices, mh-1 with mh = pi^{-1}(m) the largest subtensors, and 0 stands for mh-1.
 * The remaining modes form two contiguous blocks, inner between the fused modes and m and outer after m.
 * Call i therefore starts at a + (i / inner) * outer stride + (i % inner) * inner stride, and C without mode m alike.
 */
class plan
{
public:
  static constexpr unsigned slices = 1u, subtensors = 0u;

  template<class size_t>
  plan(unsigned fused_modes, kernel k, unsigned m, unsigned p,
       size_t const*const na, size_t const*const wa, size_t const*const pia,
       size_t const*const nb,
       size_t const*const nc, size_t const*const wc, size_t const*const pic, unsigned chunks = 1u)
    : m_(m), p_(p)
    , na_(na,na+p), wa_(wa,wa+p), pia_(pia,pia+p), nb_(nb,nb+1)
    , nc_(nc,nc+p-1), wc_(wc,wc+p-1), pic_(pic,pic+p-1)
    , kernel_(k)
  {
    cols_ = na[m-1];

    auto const case67 = is_case<6>(p,m,pia) || is_case<7>(p,m,pia);
    if(chunks == 0u || (chunks > 1u && !case67))
      throw std::runtime_error("Error in tlib::ttv: chunks must be at least 1 and may exceed 1 only in cases 6 and 7.");

    if(case67 && chunks > 1u){
      nn_ = std::accumulate(na, na+p, std::size_t{1}, std::multiplies<>()) / cols_;
      if(chunks > nn_)
        throw std::runtime_error("Error in tlib::ttv: more chunks than rows to split.");
      single_ = false;
      first_  = is_case<6>(p,m,pia);
      chunks_ = chunks;
      outer_  = chunks;
      return;
    }

    if(!is_case<8>(p,m,pia))
      return;

    single_ = false;
    auto const mh = compute_inverse_pia_m(pia, pic, p, m); // also checks the layout of C
    ld_   = wa[m-1];

    auto const r = fused_modes == 0u ? mh-1 : fused_modes;
    if(r >= mh)
      throw std::runtime_error("Error in tlib::ttv: the number of fused modes must lie between 1 and pi^{-1}(m)-1.");

    rows_  = product(na, pia, 1, r+1);

    inner_ = product(na, pia, r+1, mh);
    wai_   = wa[pia[r]-1];
    wci_   = wc[pic[r]-1];   // the modes before m have the same positions in C

    outer_ = product(na, pia, mh+1, p+1);
    wao_   = wa[pia[mh]-1];
    wco_   = wc[pic[mh-1]-1];
  }

  std::size_t rows()   const { return rows_; }

  bool        single() const { return single_; }
  std::size_t outer()  const { return outer_; }
  std::size_t inner()  const { return inner_; }
  std::size_t calls()  const { return outer_*inner_; }

  /* @brief Runs the one call of cases 1 to 7 with the given number of threads */
  template<class value_t>
  void run_single(value_t const*const a, value_t const*const b, value_t *const c, unsigned threads) const
  {
    namespace ep = execution_policy;
    auto const run = [&](auto policy){
      mtv(policy, m_, p_, a, na_.data(), wa_.data(), pia_.data(), b, nb_.data(), c, nc_.data(), wc_.data(), pic_.data());
    };
    if(kernel_ == kernel::own){
      if(threads > 1u) run(ep::par);
      else             run(ep::seq);
    }
    else{
      set_blas_threads(threads);
      if(threads > 1u) run(ep::par_blas);
      else             run(ep::seq_blas);
    }
  }

  /* @brief Runs gemv call i of case 8 */
  template<class value_t>
  void run_call(std::size_t i, value_t const*const a, value_t const*const b, value_t *const c) const
  {
    if(chunks_ > 1u){
      auto const j = i*nn_/chunks_, n = (i+1)*nn_/chunks_ - j;
      auto const own = kernel_ == kernel::own;
      if(first_ && own)  gemv_row     (a+j*cols_, b, c+j, n, cols_, cols_);   // A(nn,nm) row-major
      else if(first_)    gemv_row_blas(a+j*cols_, b, c+j, n, cols_, cols_);
      else if(own)       gemv_col     (a+j,       b, c+j, n, cols_, nn_);     // A(nn,nm) column-major
      else               gemv_col_blas(a+j,       b, c+j, n, cols_, nn_);
      return;
    }
    auto const k = i / inner_, j = i % inner_;
    auto const*const aa = a + k*wao_ + j*wai_;
    auto      *const cc = c + k*wco_ + j*wci_;
    if(kernel_ == kernel::own) gemv_col     (aa, b, cc, rows_, cols_, ld_);
    else                       gemv_col_blas(aa, b, cc, rows_, cols_, ld_);
  }

private:
  unsigned m_, p_;
  std::vector<std::size_t> na_, wa_, pia_, nb_, nc_, wc_, pic_;
  kernel kernel_;
  bool single_ = true;
  std::size_t rows_ = 0, cols_ = 0, ld_ = 0;
  std::size_t nn_ = 0, chunks_ = 1;   // cases 6 and 7
  bool first_ = false;                // m = pi_1 (case 6), otherwise m = pi_p (case 7)
  std::size_t outer_ = 1, inner_ = 1;
  std::size_t wao_ = 0, wco_ = 0, wai_ = 0, wci_ = 0;
};


/* @brief Runs a plan with the threads and the schedule of a configuration, placed as spread */
template<class value_t>
inline void execute_spread(plan const& pl, config const& cf, value_t const*const a, value_t const*const b, value_t *const c)
{
  if(pl.single()){
    pl.run_single(a, b, c, cf.loop_threads * cf.blas_threads);
    return;
  }

  auto const calls = pl.calls();

  if(cf.sched == schedule::sequential || cf.loop_threads == 1u){
    set_blas_threads(cf.blas_threads);
    assert(get_blas_threads() == int(cf.blas_threads));
    for(std::size_t i = 0u; i < calls; ++i)
      pl.run_call(i, a, b, c);
    return;
  }

  auto const nested = nested_parallelism{};

  #pragma omp parallel num_threads(cf.loop_threads) proc_bind(spread)
  {
    auto const inner_blas = inner_blas_threads{cf.blas_threads};
    assert(get_blas_threads() == int(cf.blas_threads));

    if(cf.sched == schedule::loop && cf.collapse){
      #pragma omp for schedule(static)
      for(std::size_t i = 0u; i < calls; ++i)
        pl.run_call(i, a, b, c);
    }
    else if(cf.sched == schedule::loop){
      #pragma omp for schedule(static)
      for(std::size_t k = 0u; k < pl.outer(); ++k)
        for(std::size_t j = 0u; j < pl.inner(); ++j)
          pl.run_call(k*pl.inner()+j, a, b, c);
    }
    else if(cf.sched == schedule::taskloop){
      #pragma omp single
      {
        #pragma omp taskloop untied
        for(std::size_t i = 0u; i < calls; ++i)
          pl.run_call(i, a, b, c);
      }
    }
    else{
      #pragma omp single
      for(std::size_t i = 0u; i < calls; ++i){
        #pragma omp task untied firstprivate(i)
        pl.run_call(i, a, b, c);
      }
    }
  }
}


/* @brief Runs a plan with the threads, the schedule and the placement of a configuration
 *
 * compact opens a team of cores/T threads with proc_bind(spread), which gives every member a block of
 * at least T neighbouring places. Only thread 0 works, so the plan runs inside the first block.
 * The other members wait at the barrier: letting them sleep would cost a wake-up of about 5 us per call.
 * One thread runs on the first place either way.
 */
template<class value_t>
inline void execute(plan const& pl, config const& cf, value_t const*const a, value_t const*const b, value_t *const c)
{
  static const unsigned cores = get_number_cores();
  auto const threads = cf.loop_threads * cf.blas_threads;
  if(threads > cores)
    throw std::runtime_error("Error in tlib::ttv: loop threads times BLAS threads exceed the cores.");

  if(cf.place == placement::spread || threads == cores || threads == 1u){
    execute_spread(pl, cf, a, b, c);
    return;
  }

  auto const nested = nested_parallelism{3};
  #pragma omp parallel num_threads(cores/threads) proc_bind(spread)
  if(omp_get_thread_num() == 0)
    execute_spread(pl, cf, a, b, c);
}


/* @brief Maps the tags of the old interface to a number of fused modes, a kernel and a configuration */
template<class slicing_t>
constexpr unsigned fused_modes_of(slicing_t)
{
  return std::is_same_v<slicing_t, slicing_policy::subtensor_t> ? plan::subtensors : plan::slices;
}

template<class execution_t>
constexpr kernel kernel_of(execution_t)
{
  namespace ep = execution_policy;
  return std::is_same_v<execution_t, ep::sequential_t> || std::is_same_v<execution_t, ep::parallel_t> ? kernel::own : kernel::blas;
}

template<class execution_t, class fusion_t>
inline config config_of(execution_t, fusion_t, plan const& pl, unsigned loop_threads = 0u)
{
  namespace ep = execution_policy;
  static const unsigned cores = get_number_cores();
  if constexpr (std::is_same_v<execution_t, ep::sequential_t> || std::is_same_v<execution_t, ep::sequential_blas_t>)
    return {1u, 1u, schedule::sequential};
  else if constexpr (std::is_same_v<execution_t, ep::parallel_blas_t>)
    return {1u, cores, schedule::sequential};
  else if constexpr (std::is_same_v<execution_t, ep::parallel_t> || std::is_same_v<execution_t, ep::parallel_loop_t>)
    return {cores, 1u, schedule::loop, std::is_same_v<fusion_t, fusion_policy::all_t>};
  else if constexpr (std::is_same_v<execution_t, ep::parallel_taskloop_t>)
    return {cores, 1u, schedule::taskloop};
  else if constexpr (std::is_same_v<execution_t, ep::parallel_task_t>)
    return {cores, 1u, schedule::task};
  else{
    static_assert(std::is_same_v<execution_t, ep::parallel_loop_blas_t>, "This type of ttv is not defined.");
    if(pl.single())
      return {1u, cores, schedule::sequential};
    auto const split = split_threads(loop_threads, pl.calls());
    return {split.loop_threads, split.blas_threads, schedule::loop};
  }
}


/**
 * \brief Implements a tensor-times-vector-multiplication
 *
 * @tparam value_t      type of the elements, usually float or double
 * @tparam size_t       type of the extents, strides and layout elements, usually std::size_t
 * @tparam execution_t  type of the parallelization method, e.g. sequential, parallel_blas, parallel_loop
 * @tparam slicing_t    type of the slicing method, slice or subtensor
 * @tparam fusion_t     type of the loop fusion, all parallelizes every free mode, none and outer only the modes after m
 */
template<class value_t, class size_t, class execution_t, class slicing_t, class fusion_t>
inline void ttv(execution_t ep, slicing_t sp, fusion_t fp,
                unsigned const m, unsigned const p,
                value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
                value_t const*const b, size_t const*const nb,
                value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
  auto const pl = plan(fused_modes_of(sp), kernel_of(ep), m, p, na, wa, pia, nb, nc, wc, pic);
  execute(pl, config_of(ep, fp, pl), a, b, c);
}

/* @brief Parallel loop with multithreaded gemv, loop_threads = 0 gives the loop as many threads as it has iterations */
template<class value_t, class size_t, class slicing_t, class fusion_t>
inline void ttv(execution_policy::parallel_loop_blas_t ep, slicing_t sp, fusion_t fp,
                unsigned const m, unsigned const p, unsigned const loop_threads,
                value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
                value_t const*const b, size_t const*const nb,
                value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
  auto const pl = plan(fused_modes_of(sp), kernel_of(ep), m, p, na, wa, pia, nb, nc, wc, pic);
  execute(pl, config_of(ep, fp, pl, loop_threads), a, b, c);
}


template<class value_t, class size_t>
inline void ttv(
        execution_policy::combined_t, slicing_policy::combined_t, fusion_policy::all_t,
        unsigned const q, unsigned const p,
        const value_t *a, size_t const*const na, size_t const*const wa, size_t const*const pia,
        const value_t *b, size_t const*const nb, 
              value_t *c, size_t const*const nc, size_t const*const wc, size_t const*const pic
        )
{

  static const unsigned cores = get_number_cores();	

	if(!is_case<8>(p,q,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par_blas, q, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
		return;
	}

//=> compute `par-loop-count` with `par-loop` with `qD` slices
//=> IF `par-loop-count` > `num-procs` THEN use `par-loop` with `qD` slices.
//=> ELSE compute `par-loop-count` with `par-loop` with `2D` slices 
//    => IF `par-loop-count` > `num-procs` THEN use `par-loop` with `2D` slices
//    => ELSE use `par-gemv` with `qD` slices (`par-gemv` with `2D` slices does perform for non-symmetric and symmetric tensor shapes)
    
    assert(is_case<8>(p,q,pia));
    assert(q>0);
    assert(p>2);
    
    auto const qh = inverse_mode(pia, pia+p, q);

    // inner = n[pi[2]] * ... * n[pi[qh-1]] with pi[qh] = q
    auto const inner = product(na, pia, 2, qh);    
      
    // outer = n[pi[qh+1]] * n[pi[qh+2]] * ... * n[pi[p]]
    auto const outer = product(na, pia, qh+1,p+1);
        
    if( outer >= cores){
        ttv(execution_policy::par_loop, slicing_policy::subtensor, fusion_policy::all,
            q, p,
            a, na, wa, pia,
            b, nb,
            c, nc, wc, pic );
    }
    else {
      if(inner*outer >= cores) {
          ttv(execution_policy::par_loop, slicing_policy::slice, fusion_policy::all,
              q, p,
              a, na, wa, pia,
              b, nb,
              c, nc, wc, pic );
      }
      else{
          ttv(execution_policy::par_blas, slicing_policy::subtensor, fusion_policy::all,
              q, p,
              a, na, wa, pia,
              b, nb,
              c, nc, wc, pic );
      }
    }
}

/*


template<class value_t, class size_t>
inline void ttv(
        parallel_policy::batched_gemv_t, slicing_policy::subtensor_t, fusion_policy::all_t,
        unsigned const q, unsigned const p,
        const value_t *a, size_t const*const na, size_t const*const wa, size_t const*const pia,
        const value_t *b, size_t const*const nb, size_t const*const pib,
        value_t *c, size_t const*const nc, size_t const*const wc
        )
{
    auto is_cm = pib[0] == 1;

    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
    
    if(!is_case<8>(p,q,pia)){
        if(is_cm)
            mtm_cm(q, p,  a, na, pia, b, nb, c, nc );
        else
            mtm_rm(q, p,  a, na, pia, b, nb, c, nc );
    }
    else {
        assert(is_case<8>(p,q,pia));
        assert(q>0);
        assert(p>2);
#ifdef USE_MKL

        auto const qh = compute_inverse_pia_m( pia, pic, p, q );

        // num = n[pi[qh+1]] * n[pi[qh+2]] * ... * n[pi[p]]
        auto pp = product(na, pia, qh+1,p+1);

        // w[pi[q]]  = 1 * n[pi[1]] * n[pi[2]] * ... * n[pi[qh-1]]
        auto const waq = wa[pia[qh]-1];
        auto const wcq = wc[pia[qh]-1];

        // num = n[pi[1]] * n[pi[2]] * ... * n[pi[qh-1]] with pi[qh] = q
        auto const nnq = product(na, pia, 1, qh);

        auto m      = nc[q-1];
        auto nq     = na[q-1];


        using index_t = MKL_INT;
        using vector  = std::vector<value_t>;
        using ivector = std::vector<index_t>;
        using vvector = std::vector<value_t*>;

        const auto L =  is_cm ? CblasColMajor : CblasRowMajor;
        const auto Ta = std::vector<CBLAS_TRANSPOSE>(pp,CblasNoTrans);
        const auto Tb = std::vector<CBLAS_TRANSPOSE>(pp,is_cm ? CblasTrans : CblasNoTrans);

        auto Ma = ivector(pp, is_cm ? nnq :   m);
        auto Na = ivector(pp, is_cm ?   m : nnq);
        auto Ka = ivector(pp, nq);

        auto ALPHAa = vector(pp,1.0);
        auto BETAa  = vector(pp,0.0);

        auto LDAa = ivector(pp, is_cm ? nnq :  nq);
        auto LDBa = ivector(pp, is_cm ?   m : nnq);
        auto LDCa = ivector(pp, is_cm ? nnq : nnq);

        auto Ba = vvector(pp,nullptr);
        auto Aa = vvector(pp,nullptr); // (value_t*)b
        auto Ca = vvector(pp,nullptr);

        for(size_t k = 0u; k < pp; ++k){
            Aa[k] = is_cm ? (value_t*)a+k*waq : (value_t*)b;
            Ba[k] = is_cm ? (value_t*)b       : (value_t*)a+k*waq;
            Ca[k] = c+k*wcq;
        }

        const auto gcount = index_t(pp);
        const auto gsize  = ivector(pp,1);

        if constexpr (std::is_same_v<value_t,double>){
            cblas_dgemm_batch (L,Ta.data(),Tb.data(), Ma.data(),Na.data(),Ka.data(), ALPHAa.data(), (const value_t**)Aa.data(),LDAa.data(), (const value_t**)Ba.data(),LDBa.data(), BETAa.data(), Ca.data(),LDCa.data(), gcount, gsize.data());
        }
        else{
            cblas_sgemm_batch (L,Ta.data(),Tb.data(), Ma.data(),Na.data(),Ka.data(), ALPHAa.data(), (const value_t**)Aa.data(),LDAa.data(), (const value_t**)Ba.data(),LDBa.data(), BETAa.data(), Ca.data(),LDCa.data(), gcount, gsize.data());
        }
#endif
    }
}


*/



} // namespace tlib::ttv::detail

