#pragma once

// Hide newer glibc rsqrt declarations that conflict with the CUDA 13.1 headers.
// libstdc++ must also avoid calls hidden when _GNU_SOURCE is unset.
#if defined(__linux__) && __has_include(<bits/c++config.h>)
#include <bits/c++config.h>
#undef _GLIBCXX_USE_PTHREAD_COND_CLOCKWAIT
#undef _GLIBCXX_USE_PTHREAD_MUTEX_CLOCKLOCK
#endif
