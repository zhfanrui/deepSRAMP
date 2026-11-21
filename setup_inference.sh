# mature-transcript databases (transcript tables); the minimap2 index is built on first use
mkdir -p db && cd db
wget -c https://github.com/zhfanrui/deepSRAMP/releases/download/Database/db_hg38_mature.tgz
wget -c https://github.com/zhfanrui/deepSRAMP/releases/download/Database/db_mm39_mature.tgz
tar zxvf db_hg38_mature.tgz && tar zxvf db_mm39_mature.tgz
[ -d db ] && mv db/* . && rmdir db
