set -e
cd /tmp/p591camp
export COPIES_SET=2,4,8 BASE_BIN=/tmp/p591base P591BIN=/tmp/p591land
python3 run_matrix.py land-large 3 large
python3 run_matrix.py land-graphs 5 graphs
python3 run_matrix.py land-small 5 small
echo finished
