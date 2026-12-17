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

/** \brief Restores the number of BLAS threads of the calling thread at destruction, only if the ttv changed it
 *
 * set_blas_threads changes the setting of the caller: OpenBLAS built with OpenMP takes its threads from omp_set_num_threads,
 * so a ttv would otherwise leave the next parallel region of the caller with another team size.
 * A chain of ttv calls with the same count therefore makes no extra set call: the destructor reads the count and sets it
 * only when it differs. OpenBLAS with OpenMP derives its count from the OpenMP count at every call, so only that one is set.
 * The scope does nothing inside a parallel region, since a restore there would race with the sets of the other threads,
 * and nothing if the BLAS reports no count, as BLIS does before its first set.
 */
class blas_threads_scope
{
public:
  blas_threads_scope()
  {
#ifdef _OPENMP
    if(omp_in_parallel())
      return;
#endif
    previous_ = get_blas_threads();
  }

  ~blas_threads_scope()
  {
    if(previous_ <= 0 || get_blas_threads() == previous_)
      return;
#if defined USE_OPENBLAS && defined _OPENMP
    if(openblas_get_parallel() == 2){
      omp_set_num_threads(previous_);
      return;
    }
#endif
    set_blas_threads(previous_);
  }

  blas_threads_scope(blas_threads_scope const&) = delete;
  blas_threads_scope& operator=(blas_threads_scope const&) = delete;

private:
  int previous_ = 0;
};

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





/* @brief Computes number of elements between modes start and finish
 *
 * nn = n_{\pi_{start}} * n_{\pi_{start+1}} * ... * n_{\pi_{finish-1}}
 *
 * \param n dimension tuple
 * \param pi layout tuple
 * \param start starting mode (one-based)
 * \param finish end mode (one-based, excluded)
*/
template<class size_t>
inline auto product(size_t const*const n, size_t const*const pi, unsigned start, unsigned finish)
{
    size_t nn = 1;
    for(unsigned r = start-1; r<(finish-1); ++r)
        nn *= n[pi[r]-1];
    return nn;
}

/* @brief Checks the layout tuple of C against the one of A and returns pi_A^{-1}(m), the position of m in the layout of A */
template<class size_t>
inline unsigned compute_inverse_pia_m(size_t const*const pia, size_t const*const pic,  unsigned const p, unsigned const m)
{
  unsigned k = 0u;
	for(; k<p; ++k)
		if(pia[k] == m)
			break;
	if(k == p)
		throw std::runtime_error("Error in tlib::detail::compute_inverse_pia_m: the mode is not in the layout tuple of A.");
	auto const inv_pia_m = k+1; // pia^{-1}(m)

	for(auto i = 0u; i <(inv_pia_m-1); ++i)
		if(   (pia[i]>m && (pic[i]+1)!=pia[i]) || (pia[i]<m && pic[i]!=pia[i])   )
			throw std::runtime_error("Error in tlib::detail::compute_inverse_pia_m: beginning of layout tuples of both tensors are not correct.");

	for(auto i = (inv_pia_m-1); i < (p-1); ++i)
		if( (pia[i+1]>m && (pic[i]+1)!=pia[i+1]) || (pia[i+1]<m && (pic[i])!=pia[i+1])  )
			throw std::runtime_error("Error in tlib::detail::compute_inverse_pia_m: end of layout tuples of both tensors are not correct.");

	return inv_pia_m;
}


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


/* @brief Decides the gemv calls once and describes the work as outer * inner calls
 *
 * A and C may be subtensors of larger arrays whose modes are contiguous but cut: the stride of the innermost mode of the
 * layout is 1, the strides grow along the layout and the modes do not overlap. Every other stride layout throws.
 *
 * The first fused_modes modes of the layout form the rows of a column-major gemv matrix, and m forms its columns.
 * 1 gives slices, mh-1 with mh = pi^{-1}(m) the largest subtensors, and 0 stands for the most modes that are contiguous
 * in A and in C, at most mh-1. A mode joins the rows only if its stride is the stride of the mode before times its extent.
 * With m = pi_1 (case 6) the rows are the modes after m, and the gemv matrix is row-major.
 * The remaining modes are looped over. Neighbouring looped modes with fitting strides form one loop dimension.
 * The dimensions before m form inner and the dimensions after m form outer, so call i starts at the offset
 * of the mixed-radix digits of i % inner and i / inner, in A and in C.
 * Cases 1 to 7 with contiguous modes need one call over the whole tensor, and cases 6 and 7 can split it into chunks calls
 * over the rows. Chunk i covers [i*nn/chunks, (i+1)*nn/chunks), so the chunks differ by at most one row.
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
    : kernel_(k)
  {
    if(p == 0u || m == 0u || m > p)
      throw std::runtime_error("Error in tlib::ttv: the order must be positive and the mode between 1 and the order.");
    if(nb[0] != na[m-1])
      throw std::runtime_error("Error in tlib::ttv: the length of b differs from the extent of mode m.");
    if(!is_valid_view_strides(na, wa, pia, p))
      throw std::runtime_error("Error in tlib::ttv: the strides of A are not those of a subtensor with contiguous modes.");
    if(p > 1u && !is_valid_view_strides(nc, wc, pic, p-1u))
      throw std::runtime_error("Error in tlib::ttv: the strides of C are not those of a subtensor with contiguous modes.");

    auto const case67 = is_case<6>(p,m,pia) || is_case<7>(p,m,pia);
    if(chunks == 0u || (chunks > 1u && !case67))
      throw std::runtime_error("Error in tlib::ttv: chunks must be at least 1 and may exceed 1 only in cases 6 and 7.");

    if(p == 1u){
      call_ = {gemv_call::type::dot, 1u, std::size_t(na[0]), 1u};
      return;
    }

    auto const mh = compute_inverse_pia_m(pia, pic, p, m); // checks the layout of C against the one of A, also in the cases 1 to 5

    // layout positions are one-based: position r of A has mode pia[r-1], and A position x of C is x for x < mh and x-1 for x > mh
    auto const An = [&](unsigned r){ return std::size_t(na[pia[r-1]-1]); };
    auto const Aw = [&](unsigned r){ return std::size_t(wa[pia[r-1]-1]); };
    auto const Cn = [&](unsigned s){ return std::size_t(nc[pic[s-1]-1]); };
    auto const Cw = [&](unsigned s){ return std::size_t(wc[pic[s-1]-1]); };
    auto const Cpos = [mh](unsigned x){ return x < mh ? x : x-1u; };

    for(auto x = 1u; x <= p; ++x)
      if(x != mh && An(x) != Cn(Cpos(x)))
        throw std::runtime_error("Error in tlib::ttv: the extents of C differ from those of A without mode m.");

    // last position in [first,last] such that the modes first..position are contiguous in the given tensor
    auto const prefix = [](auto const& n, auto const& w, unsigned first, unsigned last, bool free_first){
      auto end = std::size_t{1};
      auto started = !free_first;
      auto pos = first-1u;
      for(auto r = first; r <= last; ++r){
        if(n(r) != 1u){
          if(!started)           started = true;
          else if(w(r) != end)   break;
          end = w(r)*n(r);
        }
        pos = r;
      }
      return pos;
    };

    auto const row_major = mh == 1u;
    auto first_loop = 0u;   // first looped position of A
    if(row_major){
      auto const ra = prefix(An, Aw, 2u, p, true) - 1u;
      auto const rc = prefix(Cn, Cw, 1u, p-1u, false);
      rows_ = 1u;
      auto const r = std::min(ra, rc);
      ld_   = 0u;
      for(auto x = 2u; x <= r+1u; ++x){
        if(ld_ == 0u && An(x) != 1u) ld_ = Aw(x);
        rows_ *= An(x);
      }
      cols_ = An(1u);
      if(ld_ == 0u) ld_ = cols_;
      ld_ = std::max(ld_, cols_);
      first_loop = r+2u;
    }
    else{
      auto rmax = std::min(prefix(An, Aw, 1u, mh-1u, false), prefix(Cn, Cw, 1u, mh-1u, false));
      auto r = rmax;
      if(is_case<8>(p,m,pia) && fused_modes != 0u){
        if(fused_modes >= mh)
          throw std::runtime_error("Error in tlib::ttv: the number of fused modes must lie between 1 and pi^{-1}(m)-1.");
        if(fused_modes > rmax)
          throw std::runtime_error("Error in tlib::ttv: the modes to fuse are not contiguous in A or C.");
        r = fused_modes;
      }
      rows_ = 1u;
      for(auto x = 1u; x <= r; ++x)
        rows_ *= An(x);
      cols_ = An(mh);
      ld_   = std::max(Aw(mh), rows_);
      first_loop = r+1u;
    }

    auto last_inner = false;
    // loop dimensions, neighbouring modes of one side of m are merged where A and C are contiguous
    for(auto x = first_loop; x <= p; ++x){
      if(x == mh || An(x) == 1u)
        continue;
      auto const side_inner = x < mh;
      auto const d = loop_dim{An(x), Aw(x), Cw(Cpos(x))};
      if(!dims_.empty() && last_inner == side_inner
         && d.wa == dims_.back().wa*dims_.back().n && d.wc == dims_.back().wc*dims_.back().n){
        dims_.back().n *= d.n;
        continue;
      }
      dims_.push_back(d);
      last_inner = side_inner;
      if(side_inner) ++inner_dims_;
    }
    for(auto i = 0u; i < dims_.size(); ++i)
      (i < inner_dims_ ? inner_ : outer_) *= dims_[i].n;

    call_.t  = row_major ? gemv_call::type::row : gemv_call::type::col;
    call_.M  = rows_;
    call_.N  = cols_;
    call_.ld = ld_;
    single_  = dims_.empty();

    if(chunks > 1u){
      if(!single_)
        throw std::runtime_error("Error in tlib::ttv: chunks need modes that are contiguous in A and in C.");
      if(chunks > rows_)
        throw std::runtime_error("Error in tlib::ttv: more chunks than rows to split.");
      single_ = false;
      chunks_ = chunks;
      outer_  = chunks;
    }
  }

  std::size_t rows()   const { return rows_; }

  bool        single() const { return single_; }
  std::size_t outer()  const { return outer_; }
  std::size_t inner()  const { return inner_; }
  std::size_t calls()  const { return outer_*inner_; }

  /* @brief Runs the one call over the whole tensor with the given number of threads */
  template<class value_t>
  void run_single(value_t const*const a, value_t const*const b, value_t *const c, unsigned threads) const
  {
    if(kernel_ == kernel::blas)
      set_blas_threads(threads);
    run_gemv(kernel_, threads, call_, a, b, c);
  }

  /* @brief Runs gemv call i, which is a chunk of the one call if the plan has chunks */
  template<class value_t>
  void run_call(std::size_t i, value_t const*const a, value_t const*const b, value_t *const c) const
  {
    if(chunks_ > 1u){
      auto const j = i*rows_/chunks_, n = (i+1)*rows_/chunks_ - j;
      auto g = call_;
      g.M = n;
      auto const row = call_.t == gemv_call::type::row;
      run_gemv(kernel_, 1u, g, a + (row ? j*ld_ : j), b, c + j);
      return;
    }
    auto offset_a = std::size_t{0}, offset_c = std::size_t{0};
    auto const digits = [&](std::size_t x, std::size_t first, std::size_t last){
      for(auto d = first; d < last; ++d){
        auto const& dim = dims_[d];
        offset_a += (x % dim.n) * dim.wa;
        offset_c += (x % dim.n) * dim.wc;
        x /= dim.n;
      }
    };
    digits(i % inner_, 0u, inner_dims_);
    digits(i / inner_, inner_dims_, dims_.size());
    run_gemv(kernel_, 1u, call_, a + offset_a, b, c + offset_c);
  }

private:
  struct loop_dim { std::size_t n, wa, wc; };

  kernel kernel_;
  gemv_call call_;
  bool single_ = true;
  std::size_t rows_ = 0, cols_ = 0, ld_ = 0;
  std::size_t chunks_ = 1;
  std::size_t outer_ = 1, inner_ = 1;
  std::vector<loop_dim> dims_;   // inner dimensions first, then the outer ones
  std::size_t inner_dims_ = 0;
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

  auto const restore = blas_threads_scope{};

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
    auto const pl = plan(plan::subtensors, kernel::blas, q, p, na, wa, pia, nb, nc, wc, pic);
    execute(pl, config_of(execution_policy::par_blas, fusion_policy::all, pl), a, b, c);
    return;
  }

  // inner = n[pi[2]] * ... * n[pi[qh-1]] with pi[qh] = q, outer = n[pi[qh+1]] * ... * n[pi[p]]
  auto const qh    = inverse_mode(pia, pia+p, q);
  auto const inner = product(na, pia, 2, qh);
  auto const outer = product(na, pia, qh+1,p+1);

  if( outer >= cores)
    ttv(execution_policy::par_loop, slicing_policy::subtensor, fusion_policy::all, q, p, a, na, wa, pia, b, nb, c, nc, wc, pic );
  else if(inner*outer >= cores)
    ttv(execution_policy::par_loop, slicing_policy::slice,     fusion_policy::all, q, p, a, na, wa, pia, b, nb, c, nc, wc, pic );
  else
    ttv(execution_policy::par_blas, slicing_policy::subtensor, fusion_policy::all, q, p, a, na, wa, pia, b, nb, c, nc, wc, pic );
}

} // namespace tlib::ttv::detail
