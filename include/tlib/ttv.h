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

#include <limits>
#include <stdexcept>

#include "detail/tensor_times_vector.h"
#include "detail/tensor.h"
#include "detail/tags.h"

namespace tlib::ttv
{
		

/**
 * \brief Implements a mode-q tensor-times-vector-multiplication C = A x_q b
 *
 * Every execution overwrites C, so C needs no initialization. A and C may be subtensors of larger arrays if their modes are
 * contiguous but cut: the stride of the innermost mode of the layout is 1, the strides grow along the layout and the modes do not overlap.
 * Every other stride layout, such as a step in the innermost mode, throws std::runtime_error.
 * For p = 1 the result C is one element, and nc, wc and pic may point to any object.
 *
 * @tparam value_t           type of the elements, float or double
 * @tparam size_t            type of the extents, strides and layout elements which is usually std::size_t
 * @tparam execution_t       type of the execution policy of tlib::ttv::execution_policy, e.g. seq, seq_blas, par, par_loop, par_blas or combined
 * @tparam slicing_t         type of the slicing policy of tlib::ttv::slicing_policy: slice or subtensor
 * @tparam fusion_t          type of the loop fusion policy of tlib::ttv::fusion_policy: none, outer or all
 *
 * \param q  mode of the contraction with 1 <= q <= p
 * \param p  rank of the array A with p > 0.
 * \param a  pointer to the array A.
 * \param na extents of the array A. Length of the tuple must be p.
 * \param wa strides of the array A. Length of the tuple must be p.
 * \param pia layout of the array A. Length of the tuple must be p.
 * \param b  pointer to the vector b, which has stride 1.
 * \param nb extents of the vector b. Length of the tuple must be 1.
 * \param c  pointer to the array C.
 * \param nc extents of the array C. Length of the tuple must be p-1.
 * \param wc strides of the array C. Length of the tuple must be p-1.
 * \param pic layout of the array C. Length of the tuple must be p-1.
 *
*/
template<class value_t, class size_t, class execution_t, class slicing_t, class fusion_t>
inline void ttv(
	execution_t ep, slicing_t sp, fusion_t fp,
	size_t const q, size_t const p,
	value_t const*const a, size_t const*const na, size_t const*const wa, size_t const*const pia,
	value_t const*const b, size_t const*const nb,
	value_t      *const c, size_t const*const nc, size_t const*const wc, size_t const*const pic
	)
{

	if(p==0)        throw std::runtime_error("Error in tlib::tensor_times_vector: input tensor order should be greater zero.");
	if(q==0 || q>p) throw std::runtime_error("Error in tlib::tensor_times_vector: contraction mode should be greater zero or less than or equal to p.");
	if(a==nullptr) 	throw std::runtime_error("Error in tlib::tensor_times_vector: pointer to input tensor A should not be zero.");
	if(b==nullptr) 	throw std::runtime_error("Error in tlib::tensor_times_vector: pointer to input vector B should not be zero.");
	if(c==nullptr) 	throw std::runtime_error("Error in tlib::tensor_times_vector: pointer to output tensor C should not be zero.");

	if(na==nullptr) throw std::runtime_error("Error in tlib::tensor_times_vector: pointer to input tensor shape vector na should not be zero.");
	if(nb==nullptr) throw std::runtime_error("Error in tlib::tensor_times_vector: pointer to input vector shape vector nb should not be zero.");
	if(wa==nullptr) throw std::runtime_error("Error in tlib::tensor_times_vector: pointer to input tensor stride vector wa should not be zero.");
	if(pia==nullptr) throw std::runtime_error("Error in tlib::tensor_times_vector: pointer to input tensor permutation vector pia should not be zero.");
	if(p>1 && (nc==nullptr || wc==nullptr || pic==nullptr)) throw std::runtime_error("Error in tlib::tensor_times_vector: pointers to the shape, stride and permutation vector of C should not be zero.");

	if(p > std::numeric_limits<unsigned>::max() || q > std::numeric_limits<unsigned>::max())
		throw std::runtime_error("Error in tlib::tensor_times_vector: the order does not fit an unsigned integer.");

	if(na[q-1] != nb[0]) throw std::runtime_error("Error in tlib::tensor_times_vector: contraction dimension of A and B are not equal.");
	
	if(!detail::is_valid_shape(na,na+p     )) throw std::runtime_error("Error in tlib::tensor_times_vector: shape vector of A is not valid.");
	if(!detail::is_valid_layout(pia,pia+p  )) throw std::runtime_error("Error in tlib::tensor_times_vector: layout vector of A is not valid.");
	if(!detail::is_valid_view_strides(na,wa,pia,unsigned(p))) throw std::runtime_error("Error in tlib::tensor_times_vector: strides of A are not those of a subtensor with contiguous modes.");

	if(p>1){
		if(!detail::is_valid_shape(nc,nc+p-1   )) throw std::runtime_error("Error in tlib::tensor_times_vector: shape vector of C is not valid.");
		if(!detail::is_valid_layout(pic,pic+p-1)) throw std::runtime_error("Error in tlib::tensor_times_vector: layout vector of C is not valid.");	
		if(!detail::is_valid_view_strides(nc,wc,pic,unsigned(p-1))) throw std::runtime_error("Error in tlib::tensor_times_vector: strides of C are not those of a subtensor with contiguous modes.");
	}

	detail::ttv(ep,sp,fp,  unsigned(q),unsigned(p), a,na,wa,pia, b,nb, c,nc,wc,pic);
}


/**
 * \brief Implements a mode-q tensor-times-vector-multiplication
 *
 */
template<class value_t, class execution_t, class slicing_t, class fusion_t>
inline auto ttv(
	std::size_t q, tensor<value_t> const& a,  tensor<value_t> const& b, 
	execution_t ep, slicing_t sp, fusion_t fp)  
{
    auto c_shape  = detail::generate_output_shape (a.shape() ,q);
    auto c_layout = detail::generate_output_layout(a.layout(),q);
	auto c        = tensor<value_t>( c_shape, c_layout  );

    ttv( ep, sp, fp, q, a.order(),
		a.data().data(), a.shape().data(), a.strides().data(), a.layout().data(),
		b.data().data(), b.shape().data(),
		c.data().data(), c.shape().data(), c.strides().data(), c.layout().data());
		
	return c;
}

} // namespace tlib::ttv

/**
 * \brief Implements a mode-q tensor-times-vector-multiplication
 *
 */
template<class value_t>
inline auto operator*(tlib::ttv::tensor_view<value_t> const& a,  tlib::ttv::tensor<value_t> const& b)
{
    return tlib::ttv::ttv(a.contraction_mode(), a.get_tensor(), b,
              tlib::ttv::execution_policy::par_loop, tlib::ttv::slicing_policy::subtensor, tlib::ttv::fusion_policy::all) ;
}
