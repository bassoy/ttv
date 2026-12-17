#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>
#include <stdexcept>
#include <cassert>
#include <numeric>
#include <algorithm>
#include <omp.h>


#include "tags.h"
#include "cases.h"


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


namespace tlib::ttv::detail {

/* @brief Lets a BLAS call or an own parallel kernel open one team below the level active in the calling thread and
 * none below that one
 *
 * A BLAS may open further teams inside its own whenever OpenMP allows another level: the sgemv of AOCL-BLAS 4.2 does
 * so for a single edge row of its sgemm, with 6 threads for each BLAS thread. One team below the caller is all a BLAS
 * or an own kernel needs, and a BLAS set to one thread opens none. The limit counts from omp_get_active_level(), so it
 * holds in every policy, inside a parallel region of the caller and whatever max-active-levels the caller set. The
 * destructor restores the value of the calling task.
*/
class blas_levels
{
public:
    blas_levels()
    {
#ifdef _OPENMP
        levels_ = omp_get_max_active_levels();
        omp_set_max_active_levels(omp_get_active_level() + 1);
#endif
    }

    ~blas_levels()
    {
#ifdef _OPENMP
        omp_set_max_active_levels(levels_);
#endif
    }

    blas_levels(blas_levels const&) = delete;
    blas_levels& operator=(blas_levels const&) = delete;

private:
    [[maybe_unused]] int levels_ = 0;
};


/* @brief The integer type of the BLAS: its calls take the extents and the leading dimension in it */
#if defined USE_MKL
using blas_int = MKL_INT;
#elif defined USE_OPENBLAS
using blas_int = blasint;
#elif defined USE_BLIS
using blas_int = f77_int;   // 64 bits in an ILP64 build of BLIS
#else
using blas_int = int;
#endif

/* @brief Converts an extent or a leading dimension to the integer of the BLAS and throws if it does not fit */
template<class size_t>
inline blas_int to_blas_int(size_t const v)
{
    if(std::size_t(v) > std::size_t(std::numeric_limits<blas_int>::max()))
        throw std::runtime_error("Error in tlib::ttv: extent " + std::to_string(std::size_t(v)) + " exceeds the integer of the BLAS.");
    return blas_int(v);
}

/** \brief computes 2d-slice-times-vector
 *
 * a is a 2d-slice (M x N) i.e. (nn x na_m) where every ROW is CONTIGUOUSLY stored in memory.
 *
 * M number of rows    i.e. the length of a's column (nn)
 * N number of columns i.e. the length of a's row    (na_m)
 *
 * lda is the number of entries between the beginnings of two neighbouring rows
 *
 * b is a vector of length N and c is a vector of length M. The kernel overwrites c.
*/
template<class value_t, class size_t>
static inline void gemv_row(
		value_t const*const __restrict a,
		value_t const*const __restrict b,
		value_t      *const __restrict c,
		size_t const M, // nn
		size_t const N, // na_m
		size_t const lda) // na_m usually as
{
	for(std::size_t i = 0; i < M; ++i){ // over row
		auto const*const __restrict arow = a+i*lda;
		auto sum = value_t{};
		#pragma omp simd reduction (+:sum)
		for(std::size_t k = 0; k < N; ++k){ // over column
			sum += arow[k] * b[k];
		}
		c[i] = sum;
	}
}


/* @brief gemv_row on the given number of threads */
template<class value_t, class size_t>
void gemv_row_parallel(
		value_t const*const __restrict a,
		value_t const*const __restrict b,
		value_t      *const __restrict c,
		size_t const M,
		size_t const N,
		size_t const lda,
		unsigned const threads)
{
    auto const levels = blas_levels{};
    #pragma omp parallel for schedule(static) num_threads(threads) proc_bind(spread)
    for(std::size_t i = 0; i < M; ++i){
        auto const*const __restrict ai = a+i*lda;
        auto sum = value_t{};
        #pragma omp simd reduction (+:sum) 
        for(std::size_t j = 0; j < N; ++j)
            sum += ai[j]*b[j];
        c[i] = sum;
    }
}


/** \brief computes 2d-slice-times-vector
 *
 * a is a 2d-slice (M x N) i.e. (na_pia_1 x na_m or nn x na_m) where every COLUMN is CONTIGUOUSLY stored in memory.
 *
 * M number of rows    i.e. the length of a's column (na_pia_1 or nn)
 * N number of columns i.e. the length of a's row    (na_m)
 *
 * lda is the stride (wa_m), the number of entries between two elements neighbouring elements of a row
 *
 * b is a vector or fiber and should point to a contiguously stored memory region of length na_m
 *
 * c is a vector or fiber of length M. The first column is stored into c and the others are added, so the kernel overwrites c
 * as a BLAS with beta = 0 does, without an extra pass over c.
 *
*/
template<class value_t, class size_t>
inline void gemv_col(
		value_t const*const __restrict a,
		value_t const*const __restrict b,
		value_t      *const __restrict c,
		size_t const M, // nn
		size_t const N, // na_m
		size_t const lda) // wa_m
{
    if(N == 0u){
        for(std::size_t j = 0; j < M; ++j)
            c[j] = value_t{};
        return;
    }

    {
        const auto bb = b[0];
        #pragma omp simd
        for(std::size_t j = 0; j < M; ++j)
            c[j] = a[j] * bb;
    }

    for(std::size_t i = 1; i < N; ++i){
        auto const*const __restrict a0 = a+i*lda;
        auto      *const __restrict c0 = c;
        const auto bb = b[i];

        #pragma omp simd // aligned (c0,a0 : 32)
        for(std::size_t j = 0; j < M; ++j){
            c0[j] += a0[j]  * bb;
        }
    }
}	


/* @brief gemv_col on the given number of threads, in blocks of 32 rows */
template<class value_t, class size_t>
void gemv_col_parallel(
		value_t const*const __restrict a,
		value_t const*const __restrict b,
		value_t      *const __restrict c,
		size_t const M,
		size_t const N,
		size_t const lda,
		unsigned const threads)
{
    auto const levels = blas_levels{};
    constexpr std::size_t MB = 32;
    const std::size_t m = M/MB;
    const std::size_t MBmod = M%MB;

    #pragma omp parallel num_threads(threads) proc_bind(spread)
    {
        #pragma omp for schedule(static) 
        for(std::size_t k = 0; k < m; ++k){
            auto const*const __restrict ak = a+k*MB;
            auto      *const __restrict ck = c+k*MB;

            for(std::size_t j = 0; j < MB; ++j)
                ck[j] = value_t{};

            for(std::size_t i = 0; i < N; ++i){
                auto const*const __restrict ai = ak+i*lda;
                auto      *const __restrict ci = ck;
                const auto bb = b[i];

                #pragma omp simd safelen(MB)
                // aligned (ci,ai : 32)
                for(std::size_t j = 0; j < MB; ++j){
                    ci[j] += ai[j]  * bb;
                }
            }
        }

        #pragma omp single
        {
            auto *const __restrict ct = c+m*MB;
            for(std::size_t j = 0; j < MBmod; ++j)
                ct[j] = value_t{};

            for(std::size_t i = 0; i < N; ++i){
                auto const*const __restrict ai = a+i*lda+m*MB;
                const auto bb = b[i];

                #pragma omp simd // aligned (ci,ai : 32)
                for(std::size_t j = 0; j < MBmod; ++j){
                    ct[j] += ai[j]  * bb;
                }
            }
        }
    }
}


/** \brief computes 2d-slice-times-vector
 *
 * the same as above only using basic linear algebra subroutines
 *
 * \note performs this with blas library
 *
*/
template<class value_t, class size_t>
inline void gemv_col_blas(
		value_t const*const __restrict a,
		value_t const*const __restrict b,
		value_t      *const __restrict c,
		size_t const M,
		size_t const N,
		size_t const lda)
{
    auto const levels = blas_levels{};
#if defined USE_MKL || defined USE_OPENBLAS || defined USE_BLIS
    if constexpr (std::is_same<value_t,float>::value || std::is_same<value_t,double>::value){
        const blas_int MM = to_blas_int(M), NN = to_blas_int(N), LDA = to_blas_int(lda), INC = 1;
        // CblasColMajor CblasNoTrans      m         n     alpha  a   lda   x  incx  beta  y   incy
        if constexpr ( std::is_same<value_t,float>::value )
            cblas_sgemv(CblasColMajor, CblasNoTrans, MM,  NN, 1.0f,  const_cast<float*const>(a),  LDA, const_cast<float*const> (b), INC,  0.0f, const_cast<float*const> (c), INC);
        else
            cblas_dgemv(CblasColMajor, CblasNoTrans, MM,  NN, 1.0 ,  const_cast<double*const>(a), LDA, const_cast<double*const>(b), INC,  0.0 , const_cast<double*const>(c), INC);
    }
    else
        gemv_col(a,b,c,M,N,lda);
#else
    gemv_col(a,b,c,M,N,lda);
#endif
}


/** \brief computes 2d-slice-times-vector
 *
 * the same as above only using basic linear algebra subroutines
 *
 * \note performs this with blas library
 *
*/
template<class value_t, class size_t>
inline void gemv_row_blas(
		value_t const*const __restrict a,
		value_t const*const __restrict b,
		value_t      *const __restrict c,
		size_t const M, // nn
		size_t const N, // na_m
		size_t const lda) // na_m usually as
{
    auto const levels = blas_levels{};
#if defined USE_MKL || defined USE_OPENBLAS || defined USE_BLIS
    if constexpr (std::is_same<value_t,float>::value || std::is_same<value_t,double>::value){
        const blas_int MM = to_blas_int(M), NN = to_blas_int(N), LDA = to_blas_int(lda), INC = 1;
        // CblasRowMajor CblasNoTrans      m         n     alpha  a   lda   x  incx  beta  y   incy
        if constexpr ( std::is_same<value_t,float>::value )
            cblas_sgemv(CblasRowMajor, CblasNoTrans, MM,  NN, 1.0f,  const_cast<float*const>(a),  LDA, const_cast<float*const> (b), INC,  0.0f, const_cast<float*const> (c),  INC);
        else
            cblas_dgemv(CblasRowMajor, CblasNoTrans, MM,  NN, 1.0 ,  const_cast<double*const>(a), LDA, const_cast<double*const>(b), INC,  0.0 , const_cast<double*const>(c),  INC);
    }
    else
        gemv_row(a,b,c,M,N,lda);
#else
    gemv_row(a,b,c,M,N,lda);
#endif
}

template<class value_t, class size_t>
inline void dot(
	value_t const*const __restrict a,
	value_t const*const __restrict b,
	value_t      *const __restrict c,
	size_t const M) // nn
{
	auto sum = value_t{};
	#pragma omp simd reduction (+:sum)
	for(std::size_t k = 0; k < M; ++k){
		sum += a[k] * b[k];
	}
	c[0] = sum;
}


template<class value_t, class size_t>
inline void dot_parallel(
	value_t const*const __restrict a,
	value_t const*const __restrict b,
	value_t      *const __restrict c,
	size_t const M, // nn
	unsigned const threads)
{
    auto const levels = blas_levels{};
	auto sum = value_t{};
	#pragma omp parallel for schedule(static) num_threads(threads) proc_bind(spread) reduction (+:sum)
	for(std::size_t k = 0; k < M; ++k){
		sum += a[k] * b[k];
	}
	c[0] = sum;
}


/* @brief Kernel of the gemv calls: BLAS or the simple loops of this file */
enum class kernel { blas, own };

/* @brief One call of cases 1 to 7 as a vector product, a row-major or a column-major matrix times vector
 *
 * dot:  c = a(0:N) . b
 * row:  A is M x N with N contiguous entries per row and lda entries between two rows
 * col:  A is M x N with M contiguous entries per column and lda entries between two columns
 */
struct gemv_call
{
    enum class type { dot, row, col };
    type        t   = type::dot;
    std::size_t M   = 1;
    std::size_t N   = 1;
    std::size_t ld  = 1;
};

/* @brief Runs a gemv call with a kernel on the given number of threads; every kernel overwrites c
 *
 * The BLAS kernels take their threads from set_blas_threads, the own kernels and the dot product from threads.
 * A dot product has no BLAS call, so the BLAS kernel computes it with the own loop.
 */
template<class value_t>
inline void run_gemv(kernel k, unsigned threads, gemv_call const& g,
                     value_t const*const a, value_t const*const b, value_t *const c)
{
    using type = gemv_call::type;
    auto const par = threads > 1u;
    switch(g.t){
    case type::dot:
        if(par) dot_parallel(a,b,c,g.N,threads); else dot(a,b,c,g.N);
        break;
    case type::row:
        if(k == kernel::blas)  gemv_row_blas(a,b,c,g.M,g.N,g.ld);
        else if(par)           gemv_row_parallel(a,b,c,g.M,g.N,g.ld,threads);
        else                   gemv_row(a,b,c,g.M,g.N,g.ld);
        break;
    case type::col:
        if(k == kernel::blas)  gemv_col_blas(a,b,c,g.M,g.N,g.ld);
        else if(par)           gemv_col_parallel(a,b,c,g.M,g.N,g.ld,threads);
        else                   gemv_col(a,b,c,g.M,g.N,g.ld);
        break;
    }
}

} // namespace tlib::ttv:detail
