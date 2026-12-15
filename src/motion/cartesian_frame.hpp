#pragma once

#include "franky/motion/reference_type.hpp"
#include "franky/types.hpp"

namespace franky::detail {

inline Affine applyCartesianOffset(const Affine &start, const Affine &offset, CartesianFrame frame) {
  if (frame == CartesianFrame::kEndEffector) return start * offset;

  // Rotate about the controlled point, leaving its position independent of the rotation.
  Affine target = Affine::Identity();
  target.translation() = start.translation() + offset.translation();
  target.linear() = offset.linear() * start.linear();
  return target;
}

}  // namespace franky::detail
