#ifndef TLIB_TTV_REFERENCE_H
#define TLIB_TTV_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace tlib::gtest
{

/* @brief A tensor-times-vector problem on buffers that may be larger than the tensors, so A and C are cut subtensors
 *
 * The buffer of A has the extents na[d] + extra, the tensor starts at a random position inside it and has the extents na.
 * The strides come from the extents of the buffer and the layout, so the modes are contiguous but cut.
 */
template<class value_t>
struct ttv_problem
{
	using size_type = std::size_t;
	size_type q = 1, p = 1;
	std::vector<size_type> na, wa, pia, nb, nc, wc, pic;
	std::vector<value_t> abuf, b, cbuf;
	size_type aoff = 0, coff = 0;

	value_t const* a() const { return abuf.data() + aoff; }
	value_t*       c()       { return cbuf.data() + coff; }
};

inline std::vector<std::size_t> view_strides(std::vector<std::size_t> const& buffer_shape, std::vector<std::size_t> const& pi)
{
	auto w = std::vector<std::size_t>(buffer_shape.size(), 1u);
	for(auto r = 1u; r < pi.size(); ++r)
		w[pi[r]-1] = w[pi[r-1]-1] * buffer_shape[pi[r-1]-1];
	return w;
}

/* @brief Builds the problem; with cut every mode of A and of C gets extra room and a random start, otherwise the tensors fill their buffers
 *
 * Every element of A and b is random, so the entries of b differ. C starts as NaN, so a kernel that adds into C fails.
 */
template<class value_t>
inline ttv_problem<value_t> make_problem(std::size_t q, std::vector<std::size_t> const& na, std::vector<std::size_t> const& pia,
                                         bool cut, std::mt19937& rng)
{
	auto pr = ttv_problem<value_t>{};
	pr.q = q; pr.p = na.size(); pr.na = na; pr.pia = pia;
	auto const p = pr.p;
	auto dist = std::uniform_real_distribution<double>(-1.0, 1.0);
	auto extra = [&](std::size_t) { return cut ? std::size_t(rng() % 3u) : std::size_t{0}; };

	auto abuf_shape = na;
	auto astart = std::vector<std::size_t>(p);
	for(auto d = 0u; d < p; ++d){ auto e = extra(d); abuf_shape[d] += e; astart[d] = e ? rng() % (e+1) : 0u; }
	pr.wa = view_strides(abuf_shape, pia);
	pr.abuf.resize(std::accumulate(abuf_shape.begin(), abuf_shape.end(), std::size_t{1}, std::multiplies<>()));
	for(auto& v : pr.abuf) v = value_t(dist(rng));
	for(auto d = 0u; d < p; ++d) pr.aoff += astart[d]*pr.wa[d];

	pr.nb = {na[q-1]};
	pr.b.resize(na[q-1]);
	for(auto& v : pr.b) v = value_t(dist(rng));

	if(p == 1u){
		pr.nc = {1u}; pr.wc = {1u}; pr.pic = {1u};
		pr.cbuf.assign(1u, std::numeric_limits<value_t>::quiet_NaN());
		return pr;
	}

	pr.nc.reserve(p-1);
	for(auto d = 0u; d < p; ++d) if(d != q-1) pr.nc.push_back(na[d]);
	pr.pic.reserve(p-1);
	for(auto r = 0u; r < p; ++r) if(pia[r] != q) pr.pic.push_back(pia[r] > q ? pia[r]-1 : pia[r]);

	auto cbuf_shape = pr.nc;
	auto cstart = std::vector<std::size_t>(p-1);
	for(auto d = 0u; d < p-1; ++d){ auto e = extra(d); cbuf_shape[d] += e; cstart[d] = e ? rng() % (e+1) : 0u; }
	pr.wc = view_strides(cbuf_shape, pr.pic);
	pr.cbuf.assign(std::accumulate(cbuf_shape.begin(), cbuf_shape.end(), std::size_t{1}, std::multiplies<>()),
	               std::numeric_limits<value_t>::quiet_NaN());
	for(auto d = 0u; d < p-1; ++d) pr.coff += cstart[d]*pr.wc[d];
	return pr;
}

/* @brief Compares the buffer of C with the naive loop over all elements of A
 *
 * The elements of the tensor C must equal the sum within a tolerance of the rounding error, and every element of the
 * buffer outside the tensor C must still be NaN, since the kernels must write inside the subtensor only.
 */
template<class value_t>
inline void expect_matches_reference(ttv_problem<value_t>& pr)
{
	auto const p = pr.p, q = pr.q;
	auto ref  = std::vector<double>(pr.cbuf.size(), 0.0);
	auto mag  = std::vector<double>(pr.cbuf.size(), 0.0);
	auto used = std::vector<char>(pr.cbuf.size(), 0);

	auto cstride = std::vector<std::size_t>(p, 0u);   // stride in C of mode d of A, 0 for mode q
	for(auto d = 0u; d < p; ++d)
		if(d != q-1) cstride[d] = pr.wc[d < q-1 ? d : d-1];

	auto idx = std::vector<std::size_t>(p, 0u);
	auto const total = std::accumulate(pr.na.begin(), pr.na.end(), std::size_t{1}, std::multiplies<>());
	for(auto n = 0ul; n < total; ++n){
		auto oa = std::size_t{0}, oc = pr.coff;
		for(auto d = 0u; d < p; ++d){ oa += idx[d]*pr.wa[d]; oc += idx[d]*cstride[d]; }
		auto const term = double(pr.a()[oa]) * double(pr.b[idx[q-1]]);
		ref[oc] += term; mag[oc] += std::abs(term); used[oc] = 1;
		for(auto d = 0u; d < p; ++d){ if(++idx[d] < pr.na[d]) break; idx[d] = 0u; }
	}

	auto const eps = double(std::numeric_limits<value_t>::epsilon());
	auto bad = 0u;
	for(auto i = 0ul; i < pr.cbuf.size() && bad < 5u; ++i){
		auto const got = double(pr.cbuf[i]);
		if(used[i]){
			if(!(std::abs(got - ref[i]) <= 16.0*eps*mag[i] + 1e-30)){ ADD_FAILURE() << "C[" << i << "] = " << got << ", expected " << ref[i]; ++bad; }
		}
		else if(!std::isnan(got)){ ADD_FAILURE() << "C[" << i << "] outside the subtensor was written: " << got; ++bad; }
	}
}

}

#endif
