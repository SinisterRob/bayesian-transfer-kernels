build_root := env_var_or_default("ROBBIT_BUILD_ROOT", env_var("HOME") + "/.cache/robbit-builds")
target_dir := env_var_or_default("CARGO_TARGET_DIR", build_root + "/cargo/actuarial/public/bayesian-transfer-kernels")

default: check

check:
    CARGO_TARGET_DIR="{{target_dir}}" cargo check --all-targets

test:
    CARGO_TARGET_DIR="{{target_dir}}" cargo test --locked --all-targets
    CARGO_TARGET_DIR="{{target_dir}}" cargo test --locked --doc
