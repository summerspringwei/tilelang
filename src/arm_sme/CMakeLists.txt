# Only the generated kernel needs Arm headers. Keep source emission portable.
list(APPEND TILE_LANG_SRCS src/arm_sme/op/builtin.cc)
