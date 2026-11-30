from flagai.rsi.modeling.modular_model_converter.__main__ import main


def pytest_configure():
    # Session fixtures run after collection, too late for module-level model imports.
    main([])
