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
	openblas_set_num_threads(num);
#elif defined USE_MKL
	mkl_set_num_threads(num);
#elif defined USE_BLIS
  bli_thread_set_num_threads(num);
#endif
}


inline int get_blas_threads()
{
#ifdef USE_OPENBLAS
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
 * OpenBLAS keeps one global value, which every variant sets again before its first call.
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

/** \brief Enables nested parallelism and disables MKL dynamic threads until destruction */
class nested_parallelism
{
public:
  nested_parallelism()
  {
#ifdef _OPENMP
    levels_ = omp_get_max_active_levels();
    omp_set_max_active_levels(std::max(levels_, 2));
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



/* @brief Recursively executes gemv over tensor slices
 * 
 * @note is applied in tensor-times-vector which uses small tensor slices
 * @note gemv_t should be a general matrix-times-vector function for matrices of column-major format
*/
template<class value_t, class size_t, class gemv_t>
inline void loops_over_gemv_slices (
    gemv_t && gemv,
    unsigned const r, // starts with p
    unsigned const q, // starts with p-1
    size_t const na_pia_1,
    size_t const na_m,
    size_t const wa_m,
    unsigned const inv_pia_m, // one-based.
    value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    value_t const*const __restrict b,
    value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    if(r>1){
        if (inv_pia_m == r) { // m == pia[p]
              //const auto qq = inv_pia_m == r ? q : q-1;
              loops_over_gemv_slices(std::forward<gemv_t>(gemv), r-1,q, na_pia_1,na_m,wa_m,inv_pia_m,   a,na,wa,pia,  b,  c,nc,wc,pic);
        }
        else{ //  inv_pia_m < r  --- m < pia[r]
            assert(q > 0u);
            for(unsigned i = 0; i < na[pia[r-1]-1]; ++i) // , a+=wa[pia[r-1]-1], c+=wc[pic[q-1]-1]
                loops_over_gemv_slices(std::forward<gemv_t>(gemv),r-1,q-1, na_pia_1,na_m,wa_m,inv_pia_m,  a+i*wa[pia[r-1]-1],na,wa,pia,  b,  c+i*wc[pic[q-1]-1],nc,wc,pic);
        }
    }
    else {
        gemv( a,b,c, na_pia_1, na_m, wa_m  );
    }
}


/* @brief Recursively executes gemv over small tensor slices
 * 
 * @note is applied in tensor-times-vector which uses small tensor slices
 * @note gemv_t should be a general matrix-times-vector function for matrices of column-major format
*/
template<class value_t, class size_t>
inline void tasks_over_gemv_slices (
    unsigned const r, // starts with p
    unsigned const q, // starts with p-1
    size_t const na_pia_1,
    size_t const na_m,
    size_t const wa_m,
    unsigned const inv_pia_m, // one-based.
    value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    value_t const*const __restrict b,
    value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    #pragma omp task untied
    if(r>1){
        if (inv_pia_m == r) { // m == pia[p]
            //const auto qq = inv_pia_m == r ? q : q-1;
            tasks_over_gemv_slices(r-1,q, na_pia_1,na_m,wa_m,inv_pia_m,   a,na,wa,pia,  b,  c,nc,wc,pic);
        }
        else{ //  inv_pia_m < r  --- m < pia[r]		
            assert(q > 0u);
            for(unsigned i = 0; i < na[pia[r-1]-1]; ++i)
              tasks_over_gemv_slices(r-1,q-1, na_pia_1,na_m,wa_m,inv_pia_m,  a+i*wa[pia[r-1]-1],na,wa,pia,  b,  c+i*wc[pic[q-1]-1],nc,wc,pic);
        }
    }
    else {
        gemv_col_blas( a,b,c, na_pia_1, na_m, wa_m  );
    }
}



/* @brief Recursively executes gemv over small tensor slices
 * 
 * @note is applied in tensor-times-vector which uses small tensor slices
 * @note gemv_t should be a general matrix-times-vector function for matrices of column-major format
*/
template<class value_t, class size_t>
inline void taskloops_over_gemv_slices (
    unsigned const r, // starts with p
    unsigned const q, // starts with p-1
    size_t const na_pia_1,
    size_t const na_m,
    size_t const wa_m,
    unsigned const inv_pia_m, // one-based.
    value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    value_t const*const __restrict b,
    value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    if(r>1){
        if (inv_pia_m == r) { // m == pia[p]
            //const auto qq = inv_pia_m == r ? q : q-1;
            taskloops_over_gemv_slices(r-1,q, na_pia_1,na_m,wa_m,inv_pia_m,   a,na,wa,pia,  b,  c,nc,wc,pic);
        }
        else{ //  inv_pia_m < r  --- m < pia[r]		
            assert(q > 0u);
            #pragma omp taskloop untied            
            for(unsigned i = 0; i < na[pia[r-1]-1]; ++i)
              taskloops_over_gemv_slices(r-1,q-1, na_pia_1,na_m,wa_m,inv_pia_m,  a+i*wa[pia[r-1]-1],na,wa,pia,  b,  c+i*wc[pic[q-1]-1],nc,wc,pic);
        }
    }
    else {
        gemv_col_blas( a,b,c, na_pia_1, na_m, wa_m  );
    }
}


/* @brief Recursively executes gemv over subtensors
 * 
 * @note is applied in tensor-times-vector which uses subtensors
 * @note gemv_t should be a general matrix-times-vector function for matrices of column-major format
 * @note pia_1[m]!=1 i.e. pia[1]!=m must hold!
*/
template<class value_t, class size_t, class gemv_t>
inline void loops_over_gemv_subtensors ( 
        gemv_t && gemv, // should be gemv_col type
        unsigned const r, // starts with p-1
        unsigned const q, // starts with p-1
	size_t const nn, // number of column elements of the matrix
	size_t const na_m, // number of row elements of the matrix
	size_t const wa_m,
        unsigned const inv_pia_m, // one-based.
	value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
	value_t const*const __restrict b,
	value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
  assert(nn > 1ul);
  assert(inv_pia_m != 1u);
	if(r>0){
		if (inv_pia_m >= r) {
			loops_over_gemv_subtensors  (std::forward<gemv_t>(gemv),r-1,q-1,nn,  na_m,wa_m,inv_pia_m,   a,na,wa,pia,  b,  c,nc,wc,pic);
		}
		  else if (inv_pia_m < r){
      assert(q > 0u);
			for(size_t i = 0; i < na[pia[r-1]-1]; ++i)
				loops_over_gemv_subtensors (std::forward<gemv_t>(gemv),r-1,q-1,nn,  na_m,wa_m,inv_pia_m,  a+i*wa[pia[r-1]-1],na,wa,pia,  b,  c+i*wc[pic[q-1]-1],nc,wc,pic);
		}
	}
	else {
		gemv(  a,b,c, nn, na_m, wa_m );
	}
}


/* @brief Recursively executes gemv over subtensors
 * 
 * @note is applied in tensor-times-vector which uses subtensors
 * @note gemv_t should be a general matrix-times-vector function for matrices of column-major format
 * @note pia_1[m]!=1 i.e. pia[1]!=m must hold!
*/
template<class value_t, class size_t>
inline void tasks_over_gemv_subtensors (
    unsigned const r, // starts with p-1
    unsigned const q, // starts with p-1
    size_t const nn, // number of column elements of the matrix
    size_t const na_m, // number of row elements of the matrix
    size_t const wa_m,
    unsigned const inv_pia_m, // one-based.
    value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    value_t const*const __restrict b,
    value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
  assert(nn > 1ul);
  assert(inv_pia_m != 1u);
  #pragma omp task untied
  if(r>0){
      if (inv_pia_m >= r) {
          tasks_over_gemv_subtensors  (r-1,q-1,nn,  na_m,wa_m,inv_pia_m,   a,na,wa,pia,  b,  c,nc,wc,pic);
      }
      else if (inv_pia_m < r){
          assert(q > 0u);
          for(size_t i = 0; i < na[pia[r-1]-1]; ++i)
              tasks_over_gemv_subtensors (r-1,q-1,nn,  na_m,wa_m,inv_pia_m,  a+i*wa[pia[r-1]-1],na,wa,pia,  b,  c+i*wc[pic[q-1]-1],nc,wc,pic);
      }
  }
  else {
      gemv_col_blas(a,b,c, nn, na_m, wa_m );
  }
}


/* @brief Recursively executes gemv over subtensors
 * 
 * @note is applied in tensor-times-vector which uses subtensors
 * @note gemv_t should be a general matrix-times-vector function for matrices of column-major format
 * @note pia_1[m]!=1 i.e. pia[1]!=m must hold!
*/
template<class value_t, class size_t>
inline void taskloops_over_gemv_subtensors (
    unsigned const r, // starts with p-1
    unsigned const q, // starts with p-1
    size_t const nn, // number of column elements of the matrix
    size_t const na_m, // number of row elements of the matrix
    size_t const wa_m,
    unsigned const inv_pia_m, // one-based.
    value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
    value_t const*const __restrict b,
    value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
  assert(nn > 1ul);
  assert(inv_pia_m != 1u);
  if(r>0){
      if (inv_pia_m >= r) {
          taskloops_over_gemv_subtensors  (r-1,q-1,nn,  na_m,wa_m,inv_pia_m,   a,na,wa,pia,  b,  c,nc,wc,pic);
      }
      else if (inv_pia_m < r){
          assert(q > 0u);
          #pragma omp taskloop untied
          for(size_t i = 0; i < na[pia[r-1]-1]; ++i)
              taskloops_over_gemv_subtensors (r-1,q-1,nn,  na_m,wa_m,inv_pia_m,  a+i*wa[pia[r-1]-1],na,wa,pia,  b,  c+i*wc[pic[q-1]-1],nc,wc,pic);
      }
  }
  else {
      gemv_col_blas(a,b,c, nn, na_m, wa_m );
  }
}




/**
 * \brief Implements a tensor-times-vector-multiplication
 *
 * Performs a slice-times-vector operation in the most inner recursion level with subtensors of A and C
 *
 * It is a more sophisticated 2d-slice-times-vector implementation.
 *
 * @tparam value_t          type of the elements, usually float or double
 * @tparam size_t size      type of the extents, strides and layout elements, usually std::size_t
 * @tparam slicing_policy   type of the slicing method, i.e. small or large
 * @tparam loop_fusion      type of the loop fusion method, i.e. fusing none, all outer or even all free fusible loops
 * @tparam parallelization  type of the loop parallelization method, i.e. sequential, parallel or parallel with blas.
*/
template<class value_t, class size_t, class execution, class slicing, class fusion>
inline void ttv(execution, slicing, fusion,
                unsigned const m, unsigned const p,
                value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
                value_t const*const b, size_t const*const nb,
                value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic );



/*
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(execution_policy::sequential_t, slicing_policy::slice_t, fusion_policy::none_t,
                unsigned const m, unsigned const p,
                value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
                value_t const*const b, size_t const*const nb,
                value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    if(!is_case<8>(p,m,pia)){
        mtv(execution_policy::seq, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
    }
    else {
        auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
        size_t const na_pia_1 = na[pia[0]-1];

        loops_over_gemv_slices(gemv_col<value_t,size_t>, p, p-1, na_pia_1, na[m-1], wa[m-1], inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
    }
}


/*
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(execution_policy::sequential_blas_t, slicing_policy::slice_t, fusion_policy::none_t,
                unsigned const m, unsigned const p,
		value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
		value_t const*const b, size_t const*const nb,
		value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    set_blas_threads_min();
    assert(get_blas_threads() == 1);
  
    if(!is_case<8>(p,m,pia)){
        mtv(execution_policy::seq_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
    }
    else {
        auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
        size_t const na_pia_1 = na[pia[0]-1];

        loops_over_gemv_slices(gemv_col_blas<value_t,size_t>, p, p-1, na_pia_1, na[m-1], wa[m-1], inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
    }
}


/*
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(execution_policy::parallel_task_t, slicing_policy::slice_t, fusion_policy::none_t,
                unsigned const m, unsigned const p,
		value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
		value_t const*const b, size_t const*const nb,
		value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    auto const nested = nested_parallelism{};
    static const unsigned cores = get_number_cores();
    if(!is_case<8>(p,m,pia)){
        set_blas_threads_max();
        assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
        mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
    }
    else {
        auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
        size_t const na_pia_1 = na[pia[0]-1];

        #pragma omp parallel num_threads(cores) 
        {
          #pragma omp single
          {
            set_blas_threads_min();
            assert(get_blas_threads() == 1);
            tasks_over_gemv_slices(p, p-1, na_pia_1, na[m-1], wa[m-1], inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
          }
        }
    }
}



/*
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(execution_policy::parallel_taskloop_t, slicing_policy::slice_t, fusion_policy::none_t,
                unsigned const m, unsigned const p,
                value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
                value_t const*const b, size_t const*const nb,
                value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    auto const nested = nested_parallelism{};
    static const unsigned cores = get_number_cores();
    if(!is_case<8>(p,m,pia)){
        set_blas_threads_max();
        assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
        mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
    }
    else {
        auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
        size_t const na_pia_1 = na[pia[0]-1];

        #pragma omp parallel num_threads(cores) 
        {
          #pragma omp single
          {
            set_blas_threads_min();
            assert(get_blas_threads() == 1);        
            taskloops_over_gemv_slices(p, p-1, na_pia_1, na[m-1], wa[m-1], inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
          }
        }
    }
}



/*
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(execution_policy::parallel_t, slicing_policy::slice_t, fusion_policy::none_t,
                unsigned const m,
                unsigned const p,
                value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
                value_t const*const b, size_t const*const nb,
                value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    if(!is_case<8>(p,m,pia)) {
        mtv(execution_policy::par,m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
    }
    else {
        auto const nested = nested_parallelism{};
        assert(is_case<8>(p,m,pia));

        auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
        size_t const na_pia_1 = na[pia[0]-1];

        // m != pia[p]
        size_t pia_p = pia[p-1];
        size_t pic_p = pic[p-2];
        assert(m > 0);
        assert(p>2);
        if(inv_pia_m == p) // m == pia[p]
            pia_p = pia[p-2], pic_p = pic[p-2];

        assert(pia[0]!=pia_p );
        assert(pia[p-1]!=m );

        const auto wa_pia_p = wa[pia_p-1];
        const auto wc_pic_p = wc[pic_p-1];

        static const unsigned cores = get_number_cores();
        #pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
        for(size_t i = 0; i < na[pia_p-1]; ++i){
            set_blas_threads_min();
            assert(get_blas_threads()==1);
            loops_over_gemv_slices(gemv_col<value_t,size_t>, p-1, p-2, na_pia_1, na[m-1], wa[m-1], inv_pia_m, a+i*wa_pia_p, na, wa, pia, b,  c+i*wc_pic_p, nc, wc, pic);
        }
    }
}

/*
 *
 *
*/
//template<class value_t>
//struct TensorTimesVector<value_t,small_slices_tag,blas_tag,outer_tag>

template<class value_t, class size_t>
inline void ttv(execution_policy::parallel_loop_t, slicing_policy::slice_t, fusion_policy::none_t, 
                unsigned const m,
                unsigned const p,
                value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
                value_t const*const b, size_t const*const nb,
		            value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic )
{
    static const unsigned cores = get_number_cores();
    if(!is_case<8>(p,m,pia)){
        set_blas_threads_max();
        assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
        mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
    }
    else {
        auto const nested = nested_parallelism{};
        assert(is_case<8>(p,m,pia));

        auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
        size_t const na_pia_1 = na[pia[0]-1];

        // m != pia[p]
        size_t pia_p = pia[p-1];
        size_t pic_p = pic[p-2];
        assert(m > 0);
        assert(p>2);

        if(inv_pia_m == p) // m == pia[p]
            pia_p = pia[p-2], pic_p = pic[p-2];

        assert(pia[0]!=pia_p );
        assert(inv_pia_m != p);

        const auto wa_pia_p = wa[pia_p-1];
        const auto wc_pic_p = wc[pic_p-1];

        #pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
        for(size_t i = 0; i < na[pia_p-1]; ++i){

            set_blas_threads_min();
            assert(get_blas_threads() == 1);

            loops_over_gemv_slices(
            gemv_col_blas<value_t,size_t>, p-1, p-2, na_pia_1, na[m-1], wa[m-1], inv_pia_m, a+i*wa_pia_p, na, wa, pia, b,  c+i*wc_pic_p, nc, wc, pic);
        }

    }
}

// parallel execution with blas using all free outer dimensions
//template<class value_t>
//struct TensorTimesVector<value_t,small_slices_tag,parallel_blas_tag,all_outer_tag> // _parallel_blas_3

template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_t, slicing_policy::slice_t, fusion_policy::outer_t,	
      unsigned const m,
      unsigned const p,
			value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const b, size_t const*const nb,
			value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
	static const unsigned cores = get_number_cores();
	if(!is_case<8>(p,m,pia)){
		set_blas_threads_max();
		assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
        auto const nested = nested_parallelism{};
		assert(is_case<8>(p,m,pia));
		
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );				

		assert(m>0);
		assert(p>2);

		assert(pia[0]!=pia[p-1] );
		assert(inv_pia_m != p);
		assert(m != pia[p-1]);
		assert(p>inv_pia_m);
		assert(inv_pia_m>0);

		auto const na_pia_1 = na[pia[0]-1];

		auto num = 1u;
		for(auto i = inv_pia_m; i < p; ++i)
			num *= na[pia[i]-1];

		auto const wa_m1 = wa[pia[inv_pia_m]-1];
		auto const wc_m1 = wc[pic[inv_pia_m-1]-1];

		#pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
		for(size_t k = 0u; k < num; ++k){
            set_blas_threads_min();
            assert(get_blas_threads()==1);

			loops_over_gemv_slices
				( gemv_col_blas<value_t,size_t>, inv_pia_m-1, inv_pia_m-1, na_pia_1, na[m-1], wa[m-1], inv_pia_m,  a+k*wa_m1 ,na,wa,pia,  b,  c+k*wc_m1,nc,wc,pic );
		}
	}
}



template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_t, slicing_policy::slice_t, fusion_policy::all_t,	
            unsigned const m,
            unsigned const p,
			value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const b, size_t const*const nb,
			value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
  static const unsigned cores = get_number_cores();
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
    auto const nested = nested_parallelism{};
		assert(is_case<8>(p,m,pia));
		assert(m > 0);
		assert(p>2);
		assert(pia[0]!=pia[p-1] );
		assert(m != pia[p-1]);

		auto const na_pia_1 = na[pia[0]-1];

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto const pia_pair = divide_layout(pia, p, m);
		auto const pia2 = pia_pair.second; // same for a and c
		assert(pia_pair.first.size() == 2);
		assert(pia2.size() > 0);

		auto const wa_pair = divide(wa, pia, p, m);
		auto const wa2 = wa_pair.second; // NOT same for a and c
		assert(wa_pair.first.size() == 2);
		assert(wa2.size() > 0);

		auto const wc_pair = divide(wc, pic, p-1);
		auto const wc2 = wc_pair.second; // NOT same for a and c
		assert(wc_pair.first.size() == 1);
		assert(wc2.size() > 0);

		assert(wc2.size() == wa2.size());

		auto const na_pair = divide(na, pia, p, m);
		auto const na2 = na_pair.second; // same for a and c
		assert(na2.size() > 0);
		
		auto const nn = std::accumulate(na2.begin(),na2.end(),1ul,std::multiplies<>());
		//auto const nn = na2.product();
		auto va2 = generate_strides(na2,pia2); // same for a and c

		#pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
		for(size_t k = 0; k < nn; ++k){

      set_blas_threads_min();
      assert(get_blas_threads()==1);
		
			auto ka = at_at_1(k, va2, wa2, pia2);
			auto kc = at_at_1(k, va2, wc2, pia2);
			auto const*const ap = a + ka;
			auto      *const cp = c + kc;
			gemv_col_blas( ap,b,cp, na_pia_1, na_m, wa_m  );
		}
	}
}


template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_blas_t, slicing_policy::slice_t, fusion_policy::all_t,	
            unsigned const m,
            unsigned const p,
			value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const b, size_t const*const nb,
			value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(get_number_cores()));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
		assert(is_case<8>(p,m,pia));
		assert(m > 0);
		assert(p>2);
		assert(pia[0]!=pia[p-1] );
		assert(m != pia[p-1]);

		auto const na_pia_1 = na[pia[0]-1];

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto const pia_pair = divide_layout(pia, p, m);
		auto const pia2 = pia_pair.second; // same for a and c
		assert(pia_pair.first.size() == 2);
		assert(pia2.size() > 0);

		auto const wa_pair = divide(wa, pia, p, m);
		auto const wa2 = wa_pair.second; // NOT same for a and c
		assert(wa_pair.first.size() == 2);
		assert(wa2.size() > 0);

		auto const wc_pair = divide(wc, pic, p-1);
		auto const wc2 = wc_pair.second; // NOT same for a and c
		assert(wc_pair.first.size() == 1);
		assert(wc2.size() > 0);

		assert(wc2.size() == wa2.size());

		auto const na_pair = divide(na, pia, p, m);
		auto const na2 = na_pair.second; // same for a and c
		assert(na2.size() > 0);
		
		auto const nn = std::accumulate(na2.begin(),na2.end(),1ul,std::multiplies<>());
		auto va2 = generate_strides(na2,pia2); // same for a and c

		for(size_t k = 0; k < nn; ++k){
      set_blas_threads_max();
      assert(get_blas_threads() > 1 || get_blas_threads() <= int(get_number_cores()));
			auto ka = at_at_1(k, va2, wa2, pia2);
			auto kc = at_at_1(k, va2, wc2, pia2);
			auto const*const ap = a + ka;
			auto      *const cp = c + kc;
			gemv_col_blas( ap,b,cp, na_pia_1, na_m, wa_m  );
		}
	}
}







// parallelize the outer dimensions with loop_threads threads, each calling gemv with cores/loop_threads threads
template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_blas_t, slicing_policy::slice_t, fusion_policy::all_t,
      unsigned const m,
      unsigned const p,
      unsigned const loop_threads,
			value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const b, size_t const*const nb,
			value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
	if(!is_case<8>(p,m,pia)){
		set_blas_threads_max();
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
		assert(is_case<8>(p,m,pia));
		assert(m > 0);
		assert(p>2);
		assert(pia[0]!=pia[p-1] );
		assert(m != pia[p-1]);

		auto const na_pia_1 = na[pia[0]-1];

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto const pia_pair = divide_layout(pia, p, m);
		auto const pia2 = pia_pair.second; // same for a and c
		assert(pia_pair.first.size() == 2);
		assert(pia2.size() > 0);

		auto const wa_pair = divide(wa, pia, p, m);
		auto const wa2 = wa_pair.second; // NOT same for a and c
		assert(wa_pair.first.size() == 2);
		assert(wa2.size() > 0);

		auto const wc_pair = divide(wc, pic, p-1);
		auto const wc2 = wc_pair.second; // NOT same for a and c
		assert(wc_pair.first.size() == 1);
		assert(wc2.size() > 0);

		assert(wc2.size() == wa2.size());

		auto const na_pair = divide(na, pia, p, m);
		auto const na2 = na_pair.second; // same for a and c
		assert(na2.size() > 0);
		
		auto const nn = std::accumulate(na2.begin(),na2.end(),1ul,std::multiplies<>());
		//auto const nn = na2.product();
		auto va2 = generate_strides(na2,pia2); // same for a and c

    // loop_threads * blas_threads <= cores, otherwise the threads oversubscribe the cores
    auto const split  = split_threads(loop_threads, nn);
    auto const nested = nested_parallelism{};

    #pragma omp parallel num_threads(split.loop_threads) proc_bind(spread)
    {
      auto const inner_blas = inner_blas_threads{split.blas_threads};

      #pragma omp for schedule(static)
      for(size_t k = 0; k < nn; ++k){
        auto ka = at_at_1(k, va2, wa2, pia2);
        auto kc = at_at_1(k, va2, wc2, pia2);
        auto const*const ap = a + ka;
        auto      *const cp = c + kc;
        gemv_col_blas( ap,b,cp, na_pia_1, na_m, wa_m  );
      }
    }
	}
}

// parallelize the outer dimensions, the loop gets as many threads as it has iterations
template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_blas_t ep, slicing_policy::slice_t sp, fusion_policy::all_t fp,
      unsigned const m,
      unsigned const p,
			value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const b, size_t const*const nb,
			value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
  ttv(ep, sp, fp, m, p, 0u, a, na, wa, pia, b, nb, c, nc, wc, pic);
}









/** \brief Implements a tensor-times-vector-multiplication with large tensor slices
 *
 * Performs a matrix-times-vector in the most inner recursion level where the matrix has the dimensions na_m x nn.
 * Squeezed matrix is a subtensor where we assume large memory
 * It is a very simply matrix-times-vector implementation.
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(
			execution_policy::sequential_t, slicing_policy::subtensor_t, fusion_policy::none_t,
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{

	if(!is_case<8>(p,m,pia)){
		mtv(execution_policy::seq, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
		assert(is_case<8>(p,m,pia));
		assert(m>0);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
		auto const n = compute_ninvpia( na, pia, inv_pia_m );
		assert(n == wa_m);
		loops_over_gemv_subtensors( gemv_col<value_t,size_t>, p, p-1, n, na_m, wa_m, inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
	}
}


/** \brief Implements a tensor-times-vector-multiplication with large tensor slices
 *
 * Performs a matrix-times-vector in the most inner recursion level where the matrix has the dimensions na_m x nn.
 * Squeezed matrix is a subtensor where we assume large memory
 * It is a very simply matrix-times-vector implementation.
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(
			execution_policy::sequential_blas_t, slicing_policy::subtensor_t, fusion_policy::none_t,
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{

  set_blas_threads_min();

	if(!is_case<8>(p,m,pia)){
		mtv(execution_policy::seq_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
		assert(is_case<8>(p,m,pia));
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );

		assert(m>0);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto const n = compute_ninvpia( na, pia, inv_pia_m );
		assert(n == wa_m);
		loops_over_gemv_subtensors( 
		    gemv_col_blas<value_t,size_t>, p, p-1, n, na_m, wa_m, inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
	}
}


/** \brief Implements a tensor-times-vector-multiplication with large tensor slices
 *
 * Performs a matrix-times-vector in the most inner recursion level where the matrix has the dimensions na_m x nn.
 * Squeezed matrix is a subtensor where we assume large memory
 * It is a very simply matrix-times-vector implementation.
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_task_t, slicing_policy::subtensor_t, fusion_policy::none_t,
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
  static const unsigned cores = get_number_cores();
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
  	auto const nested = nested_parallelism{};
		assert(is_case<8>(p,m,pia));
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );

		assert(m>0);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto const n = compute_ninvpia( na, pia, inv_pia_m );
		assert(n == wa_m);

    #pragma omp parallel num_threads(cores) 
    {
      set_blas_threads_min();
      assert(get_blas_threads() == 1);
      #pragma omp single
      {
		    tasks_over_gemv_subtensors(p, p-1, n, na_m, wa_m, inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
		  }
		}
	}
}



/** \brief Implements a tensor-times-vector-multiplication with large tensor slices
 *
 * Performs a matrix-times-vector in the most inner recursion level where the matrix has the dimensions na_m x nn.
 * Squeezed matrix is a subtensor where we assume large memory
 * It is a very simply matrix-times-vector implementation.
 *
 *
*/
template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_taskloop_t, slicing_policy::subtensor_t, fusion_policy::none_t,
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
  static const unsigned cores = get_number_cores();
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
	  auto const nested = nested_parallelism{};
		assert(is_case<8>(p,m,pia));
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );

		assert(m>0);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];
		
		auto const n = compute_ninvpia( na, pia, inv_pia_m );
		assert(n == wa_m);

    #pragma omp parallel num_threads(cores) 
    {
      set_blas_threads_min();
      assert(get_blas_threads() == 1);    
      #pragma omp single
      {
		    taskloops_over_gemv_subtensors(p, p-1, n, na_m, wa_m, inv_pia_m, a, na, wa, pia, b,  c, nc, wc, pic);
		  }
		}
	}
}



template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_t, slicing_policy::subtensor_t, fusion_policy::none_t,	
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
  static const unsigned cores = get_number_cores();
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
  	auto const nested = nested_parallelism{};
		assert(is_case<8>(p,m,pia));
		assert(m>0);
				
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		// m != pia[0] && m != pia[p-1]
		assert(p>2);
		assert(inv_pia_m != p);

		auto maxp = size_t{};
		for(auto k = inv_pia_m; k <= p; ++k)
			if(maxp < k) // inv_pia_m < maxp &&
				maxp = k;
		assert(maxp >= 2);
		assert(inv_pia_m != maxp);

		auto n = compute_ninvpia( na, pia, inv_pia_m ); // this is for the most inner computation
		assert(n == wa_m);

		#pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
		for(size_t i = 0; i < na[pia[maxp-1]-1]; ++i){
      set_blas_threads_min();
      assert(get_blas_threads() == 1);
			loops_over_gemv_subtensors
				( gemv_col<value_t,size_t>, p-1,p-2,n,  na_m,wa_m,inv_pia_m,  
				a+i*wa[pia[maxp-1]-1],na,wa,pia,  b,  c+i*wc[pic[maxp-2]-1],nc,wc,pic );
		}
	}
}


template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_t, slicing_policy::subtensor_t, fusion_policy::none_t,
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
  static const unsigned cores = get_number_cores();
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {		
    auto const nested = nested_parallelism{};
		assert(m>0);			
		assert(p>2);
		assert(is_case<8>(p,m,pia));
					
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );
		assert(inv_pia_m!=p);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];


		auto maxp = size_t{};
		for(auto k = inv_pia_m; k <= p; ++k)
			if(maxp < k) // inv_pia_m < maxp &&
				maxp = k;

		assert(maxp >= 2);
		assert(inv_pia_m != maxp);

		auto n = compute_ninvpia( na, pia, inv_pia_m ); // this is for the most inner computation
		assert(n == wa_m);

		#pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
		for(size_t i = 0; i < na[pia[maxp-1]-1]; ++i){
      set_blas_threads_min();
      assert(get_blas_threads() == 1);
			loops_over_gemv_subtensors 
				(gemv_col_blas<value_t,size_t>, p-1,p-2,n,  na_m,wa_m,inv_pia_m,  a+i*wa[pia[maxp-1]-1],na,wa,pia,  b,  c+i*wc[pic[maxp-2]-1],nc,wc,pic);
		}
	}
}


template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_t, slicing_policy::subtensor_t, fusion_policy::all_t,
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
    static const unsigned cores = get_number_cores();
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(cores));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
    auto const nested = nested_parallelism{};
		assert(is_case<8>(p,m,pia));
		assert(m>0);
		
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );

		assert(p>2);
		assert(inv_pia_m!=p);

		assert(p>inv_pia_m);
		assert(inv_pia_m>0);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto num = 1u;
		for(auto i = inv_pia_m; i < p; ++i)
			num *= na[pia[i]-1];

		auto const wa_m1 = wa[pia[inv_pia_m  ]-1];
		auto const wc_m1 = wc[pic[inv_pia_m-1]-1];

		#pragma omp parallel for schedule(static) num_threads(cores) proc_bind(spread)
		for(size_t i = 0; i < num; ++i){
		
      set_blas_threads_min();
      assert(get_blas_threads() == 1);
		
			loops_over_gemv_subtensors
				(gemv_col_blas<value_t,size_t>,  inv_pia_m-1, inv_pia_m-1, wa_m, na_m, wa_m, inv_pia_m, a+i*wa_m1,na,wa,pia,    b,   c+i*wc_m1,nc,wc,pic );
		}
	}
}


template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_blas_t, slicing_policy::subtensor_t, fusion_policy::all_t,
      unsigned const m,
      unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(get_number_cores()));
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {		
		assert(is_case<8>(p,m,pia));
		assert(m>0);
		
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );

		assert(p>2);
		assert(inv_pia_m!=p);

		assert(p>inv_pia_m);
		assert(inv_pia_m>0);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto num = 1u;
		for(auto i = inv_pia_m; i < p; ++i)
			num *= na[pia[i]-1];

		auto const wa_m1 = wa[pia[inv_pia_m  ]-1];
		auto const wc_m1 = wc[pic[inv_pia_m-1]-1];

    set_blas_threads_max();
    assert(get_blas_threads() > 1 || get_blas_threads() <= int(get_number_cores()));
		
		for(size_t i = 0; i < num; ++i){
			loops_over_gemv_subtensors
				(gemv_col_blas<value_t,size_t>,  inv_pia_m-1, inv_pia_m-1, wa_m, na_m, wa_m, inv_pia_m, a+i*wa_m1,na,wa,pia,    b,   c+i*wc_m1,nc,wc,pic );
		}
	}
}



// parallelize the outer dimensions with loop_threads threads, each calling gemv with cores/loop_threads threads
template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_blas_t, slicing_policy::subtensor_t, fusion_policy::all_t,
            unsigned const m,
            unsigned const p,
            unsigned const loop_threads,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
	if(!is_case<8>(p,m,pia)){
    set_blas_threads_max();
		mtv(execution_policy::par_blas, m, p,  a, na, wa, pia,  b, nb,  c, nc, wc, pic);
	}
	else {
		assert(is_case<8>(p,m,pia));
		assert(m>0);
		
		auto const inv_pia_m = compute_inverse_pia_m( pia, pic, p, m );

		assert(p>2);
		assert(inv_pia_m!=p);

		assert(p>inv_pia_m);
		assert(inv_pia_m>0);

		auto const na_m = na[m-1];
		auto const wa_m = wa[m-1];

		auto num = 1u;
		for(auto i = inv_pia_m; i < p; ++i)
			num *= na[pia[i]-1];

		auto const wa_m1 = wa[pia[inv_pia_m  ]-1];
		auto const wc_m1 = wc[pic[inv_pia_m-1]-1];
		
    // loop_threads * blas_threads <= cores, otherwise the threads oversubscribe the cores
    auto const split  = split_threads(loop_threads, num);
    auto const nested = nested_parallelism{};

    #pragma omp parallel num_threads(split.loop_threads) proc_bind(spread)
    {
      auto const inner_blas = inner_blas_threads{split.blas_threads};

      #pragma omp for schedule(static)
      for(size_t i = 0; i < num; ++i){
        loops_over_gemv_subtensors
          (gemv_col_blas<value_t,size_t>,  inv_pia_m-1, inv_pia_m-1, wa_m, na_m, wa_m, inv_pia_m, a+i*wa_m1,na,wa,pia,    b,   c+i*wc_m1,nc,wc,pic );
      }
    }
	}
}

// parallelize the outer dimensions, the loop gets as many threads as it has iterations
template<class value_t, class size_t>
inline void ttv(
			execution_policy::parallel_loop_blas_t ep, slicing_policy::subtensor_t sp, fusion_policy::all_t fp,
            unsigned const m,
            unsigned const p,
			value_t const*const __restrict a, size_t const*const na, size_t const*const wa, size_t const*const pia,
			value_t const*const __restrict b, size_t const*const nb,
			value_t      *const __restrict c, size_t const*const nc, size_t const*const wc, size_t const*const pic
			)
{
  ttv(ep, sp, fp, m, p, 0u, a, na, wa, pia, b, nb, c, nc, wc, pic);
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

