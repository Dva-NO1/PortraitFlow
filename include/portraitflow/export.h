#ifndef PORTRAITFLOW_EXPORT_H
#define PORTRAITFLOW_EXPORT_H

#define PORTRAITFLOW_VERSION_MAJOR 1
#define PORTRAITFLOW_VERSION_MINOR 0
#define PORTRAITFLOW_VERSION_PATCH 1
#define PORTRAITFLOW_VERSION_STRING "1.0.1"
#define PORTRAITFLOW_ABI_VERSION 1U

#if defined(PORTRAITFLOW_SHARED)
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(PORTRAITFLOW_EXPORTS)
#      define PF_API __declspec(dllexport)
#    else
#      define PF_API __declspec(dllimport)
#    endif
#  elif defined(__GNUC__) || defined(__clang__)
#    define PF_API __attribute__((visibility("default")))
#  else
#    define PF_API
#  endif
#else
#  define PF_API
#endif

#endif /* PORTRAITFLOW_EXPORT_H */
