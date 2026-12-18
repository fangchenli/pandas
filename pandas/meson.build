inc_pd = include_directories('_libs/include')

subdir('_libs')

subdirs_list = [
    '_config',
    '_testing',
    'api',
    'arrays',
    'compat',
    'core',
    'errors',
    'io',
    'lazy',
    'plotting',
    'tests',
    'tseries',
    'util',
]
foreach subdir : subdirs_list
    if subdir == 'lazy'
        # Don't ship development-only material (benchmark scripts, result
        # reports, design docs, and the README that points to them) in the
        # installed package
        install_subdir(
            subdir,
            install_dir: py.get_install_dir() / 'pandas',
            exclude_directories: ['benchmarks', 'docs'],
            exclude_files: ['README.md'],
        )
    else
        install_subdir(subdir, install_dir: py.get_install_dir() / 'pandas')
    endif
endforeach

top_level_py_list = [
    '__init__.py',
    '_typing.py',
    'conftest.py',
    'testing.py',
]
py.install_sources(top_level_py_list, subdir: 'pandas')
