#!/bin/zsh
# usage: build_within.sh <label> <approx-chol commit> — within f4e6d713 (#614's branch) built against that
# approx-chol commit by a path patch, into venv-<label> beside the scratch dir $SCRATCH.
set -e
label=$1 rev=$2 S=${SCRATCH:?set SCRATCH}
NF=${NUMFABER:-$HOME/Projects/numfaber}; AC=${0:a:h:h}
[ -d $S/within-614 ] || { sh $NF/scripts/scratch_copy.sh $HOME/Projects/within f4e6d713 $S/within-614 >/dev/null
  printf '\n[patch.crates-io]\napprox-chol = { path = "PATCH" }\n' >> $S/within-614/Cargo.toml
  sed -i '' 's/approx-chol = { version = "0.8.2"/approx-chol = { version = "0.9"/' $S/within-614/crates/within/Cargo.toml
  # #623: the dump patch built in; it writes only under PROBE_DUMP_DIR.
  git -C $S/within-614 apply ${0:a:h}/within-dump.patch; }
[ -d $S/ac-$label ] || sh $NF/scripts/scratch_copy.sh $AC $rev $S/ac-$label >/dev/null
sed -i '' "s|^approx-chol = { path = \".*\" }|approx-chol = { path = \"$S/ac-$label/crates/approx-chol\" }|" $S/within-614/Cargo.toml
[ -d $S/venv-$label ] || uv venv -q --python 3.12 $S/venv-$label
rm -rf $S/wheels-$label
( cd $S/within-614 && CARGO_TARGET_DIR=$S/target-w614 maturin build --release -q -o $S/wheels-$label -i $S/venv-$label/bin/python 2>&1 | grep -E "^error|Built wheel" | tail -3 )
uv pip install -q --reinstall -p $S/venv-$label/bin/python $S/wheels-$label/*.whl numpy scipy
echo "[build] $label within f4e6d713 + approx-chol $(git -C $S/ac-$label log -1 --format=%s | cut -c1-40)"
