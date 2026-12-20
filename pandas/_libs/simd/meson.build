host_cpu = host_machine.cpu_family()

simd_config = configuration_data()
if host_cpu == 'aarch64'
    simd_target = 'neon'
    simd_config.set('PANDAS_HAVE_NEON', 1)
elif host_cpu == 'x86_64'
    simd_target = 'sse2'
    simd_config.set('PANDAS_HAVE_SSE2', 1)
else
    simd_target = 'scalar'
    simd_config.set('PANDAS_HAVE_SCALAR', 1)
endif

if simd_target != 'scalar'
    xsimd_dep = dependency('xsimd', version: '>=14.2')
    moments_deps = [xsimd_dep]
else
    moments_deps = []
endif

configure_file(
    output: 'pandas_simd_config.h',
    configuration: simd_config,
)

simd_config_inc = include_directories('.')

moments_lib = static_library(
    'moments_@0@'.format(simd_target),
    'moments_@0@.cpp'.format(simd_target),
    include_directories: [inc_pd],
    dependencies: moments_deps,
    cpp_args: strict_c_args,
)

moments_simd_dep = declare_dependency(
    link_with: moments_lib,
    include_directories: [inc_pd],
)

# Selection kernels of the lazy engine. The baseline above is what every
# x86-64 CPU has; these kernels want AVX-512F (compare to a bit mask, then
# one instruction packs the kept rows), so that one file is compiled with
# it enabled and lazy_select.cpp asks the CPU at run time before using it.
cpp = meson.get_compiler('cpp')
lazy_select_args = []
lazy_select_links = []
lazy_select_deps = []
if host_cpu == 'x86_64'
    if cpp.get_argument_syntax() == 'msvc'
        lazy_select_avx512_args = ['/arch:AVX512']
    else
        lazy_select_avx512_args = ['-mavx512f']
    endif
    if cpp.has_multi_arguments(lazy_select_avx512_args)
        lazy_select_args += ['-DPANDAS_LAZY_SELECT_AVX512']
        lazy_select_deps += [xsimd_dep]
        lazy_select_links += static_library(
            'lazy_select_avx512',
            'lazy_select_avx512.cpp',
            include_directories: [inc_pd],
            dependencies: [xsimd_dep],
            cpp_args: strict_c_args + lazy_select_avx512_args,
        )
    endif
endif

lazy_select_lib = static_library(
    'lazy_select',
    'lazy_select.cpp',
    include_directories: [inc_pd],
    dependencies: lazy_select_deps,
    cpp_args: strict_c_args + lazy_select_args,
    link_with: lazy_select_links,
)

lazy_select_dep = declare_dependency(
    link_with: lazy_select_lib,
    include_directories: [inc_pd],
)

# The lazy engine's literal search over string buffers, for the baseline
# architecture (where xsimd has one).
lazy_strfind_args = []
if simd_target != 'scalar'
    lazy_strfind_args += ['-DPANDAS_LAZY_STRFIND_SIMD']
endif

lazy_strfind_lib = static_library(
    'lazy_strfind',
    'lazy_strfind.cpp',
    include_directories: [inc_pd],
    dependencies: moments_deps,
    cpp_args: strict_c_args + lazy_strfind_args,
)

lazy_strfind_dep = declare_dependency(
    link_with: lazy_strfind_lib,
    include_directories: [inc_pd],
)
