#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/TaylorCertificate.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::covariance;
constexpr Limits ample{.elements = 4096U, .bytes = 1048576U, .evaluations = 0U};

void certificateBounds() {
  const Vector center{1U, 0.0};
  Vector third{1U, 6.0};
  Vector sigma{1U, 0.0};
  std::array<PolynomialIntervalEvidence, 1> intervals{
      {{.lower = -2.0,
        .upper = 2.0,
        .delta = 1.0,
        .shrunken = {.lower = 1.0, .upper = 1.0},
        .expanded = {.lower = 1.0, .upper = 1.0}}}};
  TaylorRemainderInput input{.input_center = center.view(),
                             .support_radius = 1.0,
                             .third_derivative_bounds = third.view(),
                             .polynomial_standard_deviations = sigma.view(),
                             .exterior_remainder_l2 = std::nullopt,
                             .intervals = intervals};
  auto result = certifyTaylorRemainder(input, ample);
  VSS_CHECK(result);
  VSS_CHECK(result.value().remainder_l2.at(0U) == 1.0);
  VSS_CHECK(result.value().mean_absolute_error.at(0U) == 1.0);
  VSS_CHECK(result.value().covariance_absolute_error.at(0U, 0U) == 1.0);
  VSS_CHECK(result.value().interval_probability.has_value());
  VSS_CHECK(result.value()
                .interval_probability.value_or(std::vector<ProbabilityBounds>{})
                .at(0)
                .lower == 0.0);
  VSS_CHECK(result.value()
                .interval_probability.value_or(std::vector<ProbabilityBounds>{})
                .at(0)
                .upper == 1.0);
  sigma.at(0U) = 1.0;
  result = certifyTaylorRemainder(input, ample);
  VSS_CHECK(result &&
            result.value().covariance_absolute_error.at(0U, 0U) == 3.0);
  third.at(0U) = 0.0;
  input.intervals = {};
  result = certifyTaylorRemainder(input, ample);
  VSS_CHECK(result && result.value().remainder_l2.at(0U) == 0.0);
  VSS_CHECK(!result.value().interval_probability);
  third.at(0U) = 18.0;
  const Vector exterior{1U, 4.0};
  input.exterior_remainder_l2 = exterior.view();
  result = certifyTaylorRemainder(input, ample);
  VSS_CHECK(result && result.value().remainder_l2.at(0U) == 5.0);
  input.exterior_remainder_l2 = std::nullopt;
  intervals[0] = {.lower = 0.0,
                  .upper = 1.0,
                  .delta = 1.0,
                  .shrunken = {.lower = 0.0, .upper = 0.0},
                  .expanded = {.lower = 0.5, .upper = 0.75}};
  input.intervals = intervals;
  third.at(0U) = 0.0;
  result = certifyTaylorRemainder(input, ample);
  VSS_CHECK(result);
  VSS_CHECK(result.value().interval_probability.has_value());
  VSS_CHECK(result.value()
                .interval_probability.value_or(std::vector<ProbabilityBounds>{})
                .at(0)
                .lower == 0.0);
  VSS_CHECK(result.value()
                .interval_probability.value_or(std::vector<ProbabilityBounds>{})
                .at(0)
                .upper == 0.75);
  intervals[0].shrunken = {.lower = 0.1, .upper = 0.1};
  const auto invalid = certifyTaylorRemainder(input, ample);
  VSS_CHECK(!invalid && invalid.status().code() == ErrorCode::InvalidDomain);
  input.intervals = {};
  for (const Scalar value : {-1.0, std::numeric_limits<Scalar>::infinity(),
                             std::numeric_limits<Scalar>::quiet_NaN()}) {
    third.at(0U) = value;
    VSS_CHECK(!certifyTaylorRemainder(input, ample));
    third.at(0U) = 1.0;
    sigma.at(0U) = value;
    VSS_CHECK(!certifyTaylorRemainder(input, ample));
    sigma.at(0U) = 1.0;
  }
  input.support_radius = std::numeric_limits<Scalar>::max();
  const auto overflow = certifyTaylorRemainder(input, ample);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  input.support_radius = 1.0;
  const auto limited = certifyTaylorRemainder(
      input, Limits{.elements = 0U, .bytes = 0U, .evaluations = 0U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  // The byte budget includes exact-arithmetic workspace. Find its actual
  // boundary without assuming a particular allocator growth strategy.
  std::size_t low = 0U;
  std::size_t high = ample.bytes;
  while (low < high) {
    const std::size_t mid = low + ((high - low) / 2U);
    const auto probe = certifyTaylorRemainder(
        input,
        Limits{.elements = ample.elements, .bytes = mid, .evaluations = 0U});
    if (probe) {
      high = mid;
    } else {
      VSS_CHECK(probe.status().code() == ErrorCode::ResourceLimit);
      low = mid + 1U;
    }
  }
  VSS_CHECK(low > 0U);
  VSS_CHECK(certifyTaylorRemainder(
      input,
      Limits{.elements = ample.elements, .bytes = low, .evaluations = 0U}));
  VSS_CHECK(!certifyTaylorRemainder(input, Limits{.elements = ample.elements,
                                                  .bytes = low - 1U,
                                                  .evaluations = 0U}));
  // A non-dyadic interior bound must be rounded outward.
  third.at(0U) = 1.0;
  result = certifyTaylorRemainder(input, ample);
  VSS_CHECK(result && result.value().remainder_l2.at(0U) >= 1.0 / 6.0);
  VSS_CHECK(result.value().remainder_l2.at(0U) <=
            std::nextafter(1.0 / 6.0, 1.0));
  const Vector empty;
  input.input_center = empty.view();
  const auto dimensions = certifyTaylorRemainder(input, ample);
  VSS_CHECK(!dimensions &&
            dimensions.status().code() == ErrorCode::DimensionMismatch);
}
// X is equally likely to be -1 or +1. P=(X,2X), R=(X^3,X^3).
// The two third-derivative bounds are 6 on [-1,1].
void finiteSupportCertificate() {
  const Vector center{1U, 0.0};
  const Vector third{2U, 6.0};
  Vector sigma{2U, 1.0};
  sigma.at(1U) = 2.0;
  const std::array<PolynomialIntervalEvidence, 2> intervals{
      {{.lower = -1.0,
        .upper = 1.0,
        .delta = 0.5,
        .shrunken = {.lower = 0.0, .upper = 0.0},
        .expanded = {.lower = 1.0, .upper = 1.0}},
       {.lower = -3.0,
        .upper = 3.0,
        .delta = 1.0,
        .shrunken = {.lower = 1.0, .upper = 1.0},
        .expanded = {.lower = 1.0, .upper = 1.0}}}};
  const TaylorRemainderInput input{.input_center = center.view(),
                                   .support_radius = 1.0,
                                   .third_derivative_bounds = third.view(),
                                   .polynomial_standard_deviations =
                                       sigma.view(),
                                   .exterior_remainder_l2 = std::nullopt,
                                   .intervals = intervals};
  const auto result = certifyTaylorRemainder(input, ample);
  VSS_CHECK(result);
  if (!result) {
    return;
  }
  const auto& certificate = result.value();
  VSS_CHECK(certificate.interval_probability.has_value());
  if (!certificate.interval_probability) {
    return;
  }
  const std::array<std::array<Scalar, 2>, 2> polynomial_cov{{{1, 2}, {2, 4}}};
  const std::array<std::array<Scalar, 2>, 2> true_cov{{{4, 6}, {6, 9}}};
  for (Index i = 0U; i < 2U; ++i) {
    VSS_CHECK(certificate.remainder_l2.at(i) == 1.0);
    VSS_CHECK(certificate.mean_absolute_error.at(i) == 1.0);
    for (Index j = 0U; j < 2U; ++j) {
      const Scalar error =
          std::abs(true_cov.at(i).at(j) - polynomial_cov.at(i).at(j));
      VSS_CHECK(certificate.covariance_absolute_error.at(i, j) >= error);
    }
  }
  // Y=(2X,3X): the second coordinate has all its mass at the endpoints.
  const auto& bounds = *certificate.interval_probability;
  VSS_CHECK(bounds.at(0).lower <= 0.0 && bounds.at(0).upper >= 0.0);
  VSS_CHECK(bounds.at(1).lower <= 1.0 && bounds.at(1).upper >= 1.0);
  VSS_CHECK(certificate.covariance_absolute_error.at(0U, 1U) == 4.0);
}
} // namespace

int main() { // NOLINT(bugprone-exception-escape)
  certificateBounds();
  finiteSupportCertificate();
}
