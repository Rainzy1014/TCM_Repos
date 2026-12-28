"""
Step 2: Clean, normalize, and align the real 5-entity + PPI TCMHIN backbone:
  1. Prescriptions (P) & Prescription-Herb (P-H) with dosage & source:
     - GB/T 31773-2015 national-standard formulas (1,085 classic formulas, 8,478 P-H)
     - Supplemented with deduplicated formulas from zhongyi-graph
  2. Canonical Herb Alignment (H):
     - Processing prefix/suffix normalization (炙/生/炒/焦/制/酒/醋/盐/姜/法/蜜/煨/煅...)
     - GB/T Medicine_Alias + SymMap SMHB_key official alias resolution
     - Enriched with SymMap v2.0 TCM macro-attributes (四气五味, 归经, 功效分类, Pinyin, Latin)
  3. Herb-Ingredient-Target (H-I-T):
     - YuLab-SMU/TCMDATA (524,442 curated triples) aligned to canonical herbs
     - Enriched with SymMap SMIT (OB_score, PubChem_CID, MW) & SMTT (UniProt, PDB, Entrez)
  4. Human PPI (T-T):
     - STRING v12 human PPI from TCMDATA string_human_ppi.rda (236,712 high-conf edges)
  5. Curated Disease-Target (D-T) & Pathway-Target (PW-T):
     - PrimeKG curated DisGeNET/MONDO disease-protein & Reactome pathway-protein edges
     - Cross-mapped to SymMap SMDE (MeSH_id, UMLS_id, ICD10CM_id, OMIM_id)
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import os
import re
from collections import defaultdict
import numpy as np
import pandas as pd
import rdata
from pypinyin import lazy_pinyin

RAW_DIR = os.path.join(_REPO_ROOT, "/data/raw".lstrip("/"))
OUT_DIR = os.path.join(_REPO_ROOT, "/data/processed".lstrip("/"))

# Processing modifiers to strip ONLY when the base herb exists in TCMDATA/SymMap
PROCESSING_PREFIXES = [
    "生", "炙", "蜜炙", "酒炙", "醋炙", "盐炙", "姜炙", "炒", "清炒", "麸炒", "土炒",
    "米炒", "焦", "炒焦", "炒黄", "炒黑", "制", "炮", "煨", "煅", "蒸", "酒", "酒洗",
    "酒炒", "酒浸", "醋", "醋炒", "盐", "盐炒", "姜", "姜制", "法", "清", "净", "嫩",
    "老", "鲜", "干", "黑", "白", "红", "紫", "淡", "咸", "甜", "苦", "川", "广", "云",
    "怀", "杭", "辽", "北", "南", "西", "东", "建", "粉", "绵", "大", "小", "野", "山",
]
PROCESSING_SUFFIXES = [
    "炭", "霜", "末", "粉", "片", "段", "丝", "仁", "肉", "皮", "根", "叶", "花", "子", "实",
]

# Explicit high-frequency TCM herb synonyms / classical names -> canonical TCMDATA/SymMap name
MANUAL_HERB_MAP = {
    "炙甘草": "甘草",
    "生甘草": "甘草",
    "国老": "甘草",
    "熟地": "熟地黄",
    "生地": "地黄",
    "干地黄": "地黄",
    "鲜地黄": "地黄",
    "白芍药": "白芍",
    "赤芍药": "赤芍",
    "芍药": "白芍",
    "川芎": "川芎",
    "抚芎": "川芎",
    "当归身": "当归",
    "当归尾": "当归",
    "全当归": "当归",
    "法半夏": "半夏",
    "姜半夏": "半夏",
    "清半夏": "半夏",
    "制半夏": "半夏",
    "生半夏": "半夏",
    "制附子": "附子",
    "炮附子": "附子",
    "熟附子": "附子",
    "黑顺片": "附子",
    "淡附片": "附子",
    "大附子": "附子",
    "陈皮": "橘皮",
    "广陈皮": "陈皮",
    "橘红": "陈皮",
    "云茯苓": "茯苓",
    "白茯苓": "茯苓",
    "赤茯苓": "茯苓",
    "茯神": "茯苓",
    "炒白术": "白术",
    "生白术": "白术",
    "焦白术": "白术",
    "于术": "白术",
    "冬术": "白术",
    "苍术": "苍术",
    "生黄芪": "黄芪",
    "炙黄芪": "黄芪",
    "北黄芪": "黄芪",
    "绵黄芪": "黄芪",
    "绵芪": "黄芪",
    "北柴胡": "柴胡",
    "软柴胡": "柴胡",
    "醋柴胡": "柴胡",
    "炒黄芩": "黄芩",
    "酒黄芩": "黄芩",
    "枯芩": "黄芩",
    "条芩": "黄芩",
    "川黄连": "黄连",
    "姜黄连": "黄连",
    "酒黄连": "黄连",
    "川大黄": "大黄",
    "酒大黄": "大黄",
    "熟大黄": "大黄",
    "生大黄": "大黄",
    "锦纹": "大黄",
    "川厚朴": "厚朴",
    "姜厚朴": "厚朴",
    "炒枳实": "枳实",
    "麸炒枳壳": "枳壳",
    "炒酸枣仁": "酸枣仁",
    "枣仁": "酸枣仁",
    "川牛膝": "牛膝",
    "怀牛膝": "牛膝",
    "杭白菊": "菊花",
    "滁菊": "菊花",
    "贡菊": "菊花",
    "干姜": "干姜",
    "炮姜": "干姜",
    "生姜": "生姜",
    "鲜生姜": "生姜",
    "大枣": "大枣",
    "红枣": "大枣",
    "擘大枣": "大枣",
    "人参": "人参",
    "红参": "人参",
    "白参": "人参",
    "生晒参": "人参",
    "党参": "党参",
    "潞党参": "党参",
    "麦冬": "麦冬",
    "麦门冬": "麦冬",
    "天冬": "天冬",
    "天门冬": "天冬",
    "五味子": "五味子",
    "北五味子": "五味子",
    "南五味子": "五味子",
    "山茱萸": "山茱萸",
    "山萸肉": "山茱萸",
    "萸肉": "山茱萸",
    "枣皮": "山茱萸",
    "怀山药": "山药",
    "山药": "山药",
    "薯蓣": "山药",
    "牡丹皮": "牡丹皮",
    "丹皮": "牡丹皮",
    "粉丹皮": "牡丹皮",
    "泽泻": "泽泻",
    "建泽泻": "泽泻",
    "苦杏仁": "苦杏仁",
    "杏仁": "苦杏仁",
    "甜杏仁": "苦杏仁",
    "桃仁": "桃仁",
    "去皮尖桃仁": "桃仁",
    "桂枝": "桂枝",
    "嫩桂枝": "桂枝",
    "肉桂": "肉桂",
    "官桂": "肉桂",
    "桂心": "肉桂",
    "生石膏": "石膏",
    "煅石膏": "石膏",
    "芒硝": "芒硝",
    "朴硝": "芒硝",
    "玄明粉": "芒硝",
    "知母": "知母",
    "盐知母": "知母",
    "黄柏": "黄柏",
    "川黄柏": "黄柏",
    "关黄柏": "黄柏",
    "盐黄柏": "黄柏",
    "栀子": "栀子",
    "山栀": "栀子",
    "焦栀子": "栀子",
    "炒栀子": "栀子",
    "连翘": "连翘",
    "青翘": "连翘",
    "金银花": "金银花",
    "银花": "金银花",
    "双花": "金银花",
    "忍冬花": "金银花",
    "薄荷": "薄荷",
    "薄荷叶": "薄荷",
    "荆芥": "荆芥",
    "荆芥穗": "荆芥",
    "防风": "防风",
    "羌活": "羌活",
    "独活": "独活",
    "细辛": "细辛",
    "北细辛": "细辛",
    "辽细辛": "细辛",
    "川贝母": "川贝母",
    "浙贝母": "浙贝母",
    "贝母": "川贝母",
    "象贝": "浙贝母",
    "桔梗": "桔梗",
    "苦桔梗": "桔梗",
    "瓜蒌": "瓜蒌",
    "全瓜蒌": "瓜蒌",
    "瓜蒌仁": "瓜蒌子",
    "瓜蒌皮": "瓜蒌皮",
    "栝楼": "瓜蒌",
    "木香": "木香",
    "广木香": "木香",
    "云木香": "木香",
    "砂仁": "砂仁",
    "阳春砂": "砂仁",
    "缩砂仁": "砂仁",
    "白豆蔻": "豆蔻",
    "白蔻仁": "豆蔻",
    "藿香": "广藿香",
    "广藿香": "广藿香",
    "佩兰": "佩兰",
    "茵陈": "茵陈",
    "茵陈蒿": "茵陈",
    "绵茵陈": "茵陈",
    "车前子": "车前子",
    "车前草": "车前草",
    "滑石": "滑石",
    "飞滑石": "滑石",
    "生牡蛎": "牡蛎",
    "煅牡蛎": "牡蛎",
    "生龙骨": "龙骨",
    "煅龙骨": "龙骨",
    "炒神曲": "六神曲",
    "神曲": "六神曲",
    "建曲": "六神曲",
    "焦山楂": "山楂",
    "炒山楂": "山楂",
    "炒麦芽": "麦芽",
    "生麦芽": "麦芽",
    "莱菔子": "莱菔子",
    "炒莱菔子": "莱菔子",
    "延胡索": "延胡索",
    "元胡": "延胡索",
    "醋延胡索": "延胡索",
    "川楝子": "川楝子",
    "金铃子": "川楝子",
    "郁金": "郁金",
    "川郁金": "郁金",
    "广郁金": "郁金",
    "三七": "三七",
    "田七": "三七",
    "阿胶": "阿胶",
    "阿胶珠": "阿胶",
    "龟板": "龟甲",
    "炙龟板": "龟甲",
    "鳖甲": "鳖甲",
    "炙鳖甲": "鳖甲",
    "羚羊角": "羚羊角",
    "水牛角": "水牛角",
    "犀角": "水牛角",
    "地龙": "地龙",
    "广地龙": "地龙",
    "全蝎": "全蝎",
    "僵蚕": "僵蚕",
    "炒僵蚕": "僵蚕",
    "白僵蚕": "僵蚕",
    "蝉蜕": "蝉蜕",
    "蝉衣": "蝉蜕",
    "桑叶": "桑叶",
    "冬桑叶": "桑叶",
    "霜桑叶": "桑叶",
    "桑白皮": "桑白皮",
    "炙桑白皮": "桑白皮",
    "桑寄生": "桑寄生",
    "杜仲": "杜仲",
    "炒杜仲": "杜仲",
    "盐杜仲": "杜仲",
    "续断": "续断",
    "川断": "续断",
    "枸杞子": "枸杞子",
    "枸杞": "枸杞子",
    "宁枸杞": "枸杞子",
    "菟丝子": "菟丝子",
    "覆盆子": "覆盆子",
    "女贞子": "女贞子",
    "酒女贞子": "女贞子",
    "旱莲草": "墨旱莲",
    "墨旱莲": "墨旱莲",
    "巴戟天": "巴戟天",
    "肉苁蓉": "肉苁蓉",
    "淫羊藿": "淫羊藿",
    "仙灵脾": "淫羊藿",
    "补骨脂": "补骨脂",
    "破故纸": "补骨脂",
    "盐补骨脂": "补骨脂",
    "益智仁": "益智",
    "益智": "益智",
    "远志": "远志",
    "炙远志": "远志",
    "石菖蒲": "石菖蒲",
    "九节菖蒲": "石菖蒲",
    "菖蒲": "石菖蒲",
    "柏子仁": "柏子仁",
    "合欢皮": "合欢皮",
    "夜交藤": "首乌藤",
    "何首乌": "何首乌",
    "制何首乌": "何首乌",
    "制首乌": "何首乌",
    "生首乌": "何首乌",
    "首乌": "何首乌",
    "丹参": "丹参",
    "紫丹参": "丹参",
    "红花": "红花",
    "川红花": "红花",
    "西红花": "西红花",
    "益母草": "益母草",
    "鸡血藤": "鸡血藤",
    "乳香": "乳香",
    "制乳香": "乳香",
    "没药": "没药",
    "制没药": "没药",
    "五灵脂": "五灵脂",
    "蒲黄": "蒲黄",
    "生蒲黄": "蒲黄",
    "炒蒲黄": "蒲黄",
    "艾叶": "艾叶",
    "炒艾叶": "艾叶",
    "仙鹤草": "仙鹤草",
    "白茅根": "白茅根",
    "侧柏叶": "侧柏叶",
    "槐花": "槐花",
    "槐米": "槐花",
    "地榆": "地榆",
    "地榆炭": "地榆",
    "茜草": "茜草",
    "小蓟": "小蓟",
    "大蓟": "大蓟",
    "白及": "白及",
    "白芨": "白及",
    "天麻": "天麻",
    "明天麻": "天麻",
    "钩藤": "钩藤",
    "双钩藤": "钩藤",
    "石决明": "石决明",
    "珍珠母": "珍珠母",
    "代赭石": "赭石",
    "赭石": "赭石",
    "磁石": "磁石",
    "朱砂": "朱砂",
    "雄黄": "雄黄",
    "冰片": "冰片",
    "麝香": "麝香",
    "牛黄": "牛黄",
    "人工牛黄": "牛黄",
    "苏合香": "苏合香",
    "安息香": "安息香",
    "白芷": "白芷",
    "川白芷": "白芷",
    "藁本": "藁本",
    "苍耳子": "苍耳子",
    "炒苍耳子": "苍耳子",
    "辛夷": "辛夷",
    "辛夷花": "辛夷",
    "葛根": "葛根",
    "粉葛": "葛根",
    "升麻": "升麻",
    "牛蒡子": "牛蒡子",
    "炒牛蒡子": "牛蒡子",
    "淡豆豉": "淡豆豉",
    "豆豉": "淡豆豉",
    "浮萍": "浮萍",
    "紫苏叶": "紫苏叶",
    "苏叶": "紫苏叶",
    "紫苏梗": "紫苏梗",
    "苏梗": "紫苏梗",
    "紫苏子": "紫苏子",
    "苏子": "紫苏子",
    "香薷": "香薷",
    "麻黄": "麻黄",
    "炙麻黄": "麻黄",
    "生麻黄": "麻黄",
    "麻黄根": "麻黄根",
    "芦根": "芦根",
    "天花粉": "天花粉",
    "竹叶": "淡竹叶",
    "淡竹叶": "淡竹叶",
    "竹茹": "竹茹",
    "姜竹茹": "竹茹",
    "夏枯草": "夏枯草",
    "决明子": "决明子",
    "炒决明子": "决明子",
    "龙胆": "龙胆",
    "龙胆草": "龙胆",
    "苦参": "苦参",
    "白鲜皮": "白鲜皮",
    "玄参": "玄参",
    "元参": "玄参",
    "紫草": "紫草",
    "水牛角浓缩粉": "水牛角",
    "蒲公英": "蒲公英",
    "紫花地丁": "紫花地丁",
    "大青叶": "大青叶",
    "板蓝根": "板蓝根",
    "青黛": "青黛",
    "穿心莲": "穿心莲",
    "鱼腥草": "鱼腥草",
    "败酱草": "败酱草",
    "白花蛇舌草": "白花蛇舌草",
    "半枝莲": "半枝莲",
    "土茯苓": "土茯苓",
    "白头翁": "白头翁",
    "马齿苋": "马齿苋",
    "射干": "射干",
    "山豆根": "山豆根",
    "青蒿": "青蒿",
    "地骨皮": "地骨皮",
    "银柴胡": "银柴胡",
    "胡黄连": "胡黄连",
    "白薇": "白薇",
    "秦艽": "秦艽",
    "威灵仙": "威灵仙",
    "木瓜": "木瓜",
    "防己": "防己",
    "汉防己": "防己",
    "粉防己": "防己",
    "五加皮": "五加皮",
    "薏苡仁": "薏苡仁",
    "生薏苡仁": "薏苡仁",
    "炒薏苡仁": "薏苡仁",
    "米仁": "薏苡仁",
    "猪苓": "猪苓",
    "木通": "木通",
    "川木通": "川木通",
    "通草": "通草",
    "瞿麦": "瞿麦",
    "萹蓄": "萹蓄",
    "金钱草": "金钱草",
    "海金沙": "海金沙",
    "萆薢": "粉萆薢",
    "附片": "附子",
    "吴茱萸": "吴茱萸",
    "小茴香": "小茴香",
    "丁香": "丁香",
    "高良姜": "高良姜",
    "花椒": "花椒",
    "川椒": "花椒",
    "蜀椒": "花椒",
    "胡椒": "胡椒",
    "荜茇": "荜茇",
    "青皮": "青皮",
    "醋青皮": "青皮",
    "佛手": "佛手",
    "香附": "香附",
    "醋香附": "香附",
    "制香附": "香附",
    "乌药": "乌药",
    "沉香": "沉香",
    "檀香": "檀香",
    "薤白": "薤白",
    "厚朴花": "厚朴花",
    "旋覆花": "旋覆花",
    "白前": "白前",
    "前胡": "前胡",
    "天南星": "天南星",
    "制南星": "天南星",
    "胆南星": "胆南星",
    "白附子": "禹白附",
    "白芥子": "芥子",
    "炒白芥子": "芥子",
    "海藻": "海藻",
    "昆布": "昆布",
    "杏仁": "苦杏仁",
    "紫菀": "紫菀",
    "炙紫菀": "紫菀",
    "款冬花": "款冬花",
    "炙款冬花": "款冬花",
    "百部": "百部",
    "炙百部": "百部",
    "枇杷叶": "枇杷叶",
    "炙枇杷叶": "枇杷叶",
    "葶苈子": "葶苈子",
    "炒葶苈子": "葶苈子",
    "白果": "白果",
    "西洋参": "西洋参",
    "太子参": "太子参",
    "白扁豆": "白扁豆",
    "炒白扁豆": "白扁豆",
    "蜂蜜": "蜂蜜",
    "鹿茸": "鹿茸",
    "鹿角胶": "鹿角胶",
    "鹿角霜": "鹿角霜",
    "仙茅": "仙茅",
    "锁阳": "锁阳",
    "核桃仁": "核桃仁",
    "蛤蚧": "蛤蚧",
    "冬虫夏草": "冬虫夏草",
    "沙苑子": "沙苑子",
    "熟地黄": "熟地黄",
    "龙眼肉": "龙眼肉",
    "南沙参": "南沙参",
    "北沙参": "北沙参",
    "沙参": "北沙参",
    "百合": "百合",
    "石斛": "石斛",
    "玉竹": "玉竹",
    "黄精": "黄精",
    "制黄精": "黄精",
    "黑芝麻": "黑芝麻",
    "桑椹": "桑椹",
    "桑葚": "桑椹",
    "乌梅": "乌梅",
    "五倍子": "五倍子",
    "诃子": "诃子",
    "肉豆蔻": "肉豆蔻",
    "赤石脂": "赤石脂",
    "浮小麦": "浮小麦",
    "莲子": "莲子",
    "莲肉": "莲子",
    "芡实": "芡实",
    "金樱子": "金樱子",
    "桑螵蛸": "桑螵蛸",
    "海螵蛸": "海螵蛸",
    "乌贼骨": "海螵蛸",
    "椿皮": "椿皮",
    "白矾": "白矾",
    "明矾": "白矾",
    "硫黄": "硫黄",
    "蛇床子": "蛇床子",
    "使君子": "使君子",
    "槟榔": "槟榔",
    "大腹皮": "大腹皮",
    "贯众": "绵马贯众",
    "雷丸": "雷丸",
    "鹤虱": "鹤虱",
}


def parse_sql_inserts(sql_text: str, table_name: str) -> pd.DataFrame:
    pat = re.compile(
        rf"INSERT \[dbo\]\.\[{re.escape(table_name)}\] \(([^\)]+)\) VALUES \((.*)\)$",
        re.M,
    )
    rows, cols = [], None
    for m in pat.finditer(sql_text):
        if cols is None:
            cols = [c.strip().strip("[]") for c in m.group(1).split(",")]
        val_str = m.group(2)
        vals = []
        i, n = 0, len(val_str)
        while i < n:
            while i < n and val_str[i] in " ,":
                i += 1
            if i >= n:
                break
            if val_str[i : i + 2] == "N'" or val_str[i] == "'":
                i += 2 if val_str[i : i + 2] == "N'" else 1
                buf = []
                while i < n:
                    if val_str[i] == "'" and i + 1 < n and val_str[i + 1] == "'":
                        buf.append("'")
                        i += 2
                    elif val_str[i] == "'":
                        i += 1
                        break
                    else:
                        buf.append(val_str[i])
                        i += 1
                vals.append("".join(buf))
            else:
                j = i
                while j < n and val_str[j] != ",":
                    j += 1
                tok = val_str[i:j].strip()
                vals.append(None if tok.upper() == "NULL" else tok)
                i = j
        if len(vals) == len(cols):
            rows.append(dict(zip(cols, vals)))
    return pd.DataFrame(rows)


def formula_to_pinyin(cn_name: str) -> str:
    clean = re.sub(r"[（(].*?[）)]", "", str(cn_name)).strip()
    clean = re.sub(r"_\d+$", "", clean)
    py = lazy_pinyin(clean)
    return " ".join(w.capitalize() for w in py if w.isalpha())


def parse_doid_obo(obo_path: str):
    """Parse Official Disease Ontology (doid.obo) for DOID -> name, MeSH, UMLS, ICD10, OMIM, is_a."""
    terms = {}
    cur = None
    with open(obo_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line == "[Term]":
                if cur and "id" in cur and not cur.get("is_obsolete"):
                    terms[cur["id"]] = cur
                cur = {"mesh": [], "umls": [], "icd10": [], "omim": [], "synonyms": [], "is_a": []}
            elif line.startswith("[") and line.endswith("]"):
                if cur and "id" in cur and not cur.get("is_obsolete"):
                    terms[cur["id"]] = cur
                cur = None
            elif cur is not None:
                if line.startswith("id: DOID:"):
                    cur["id"] = line.split("id: ", 1)[1].strip()
                elif line.startswith("name: "):
                    cur["name"] = line.split("name: ", 1)[1].strip()
                elif line.startswith("is_obsolete: true"):
                    cur["is_obsolete"] = True
                elif line.startswith("xref: MESH:"):
                    cur["mesh"].append(line.split("xref: MESH:", 1)[1].split()[0].strip())
                elif line.startswith("xref: UMLS_CUI:"):
                    cur["umls"].append(line.split("xref: UMLS_CUI:", 1)[1].split()[0].strip())
                elif line.startswith("xref: ICD10CM:"):
                    cur["icd10"].append(line.split("xref: ICD10CM:", 1)[1].split()[0].strip())
                elif line.startswith("xref: MIM:"):
                    cur["omim"].append(line.split("xref: MIM:", 1)[1].split()[0].strip())
                elif line.startswith("synonym: \""):
                    m = re.search(r'synonym:\s*"([^"]+)"', line)
                    if m:
                        cur["synonyms"].append(m.group(1).strip())
                elif line.startswith("is_a: DOID:"):
                    cur["is_a"].append(line.split("is_a: ", 1)[1].split("!")[0].strip())
    if cur and "id" in cur and not cur.get("is_obsolete"):
        terms[cur["id"]] = cur
    return terms


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=== Step 2: Building Canonical Real TCMHIN + PPI Backbone ===")

    # 1. Load TCMDATA (524k curated Herb -> Molecule -> Target triples)
    print("[1/5] Loading YuLab-SMU/TCMDATA sysdata.rda ...")
    tcm_data = rdata.conversion.convert(
        rdata.parser.parse_file(f"{RAW_DIR}/sources/TCMDATA/R/sysdata.rda")
    )["tcm_data"].copy()
    tcm_data["Herb_cn_name"] = tcm_data["Herb_cn_name"].astype(str).str.strip()
    tcm_data["molecule"] = tcm_data["molecule"].astype(str).str.strip()
    tcm_data["target"] = tcm_data["target"].astype(str).str.strip()
    tcm_data["entrez_id"] = tcm_data["entrez_id"].astype(str).str.strip()
    tcm_herbs_set = set(tcm_data["Herb_cn_name"].unique())
    print(
        f"  TCMDATA: {len(tcm_data):,} triples | {len(tcm_herbs_set):,} herbs | "
        f"{tcm_data['molecule'].nunique():,} molecules | {tcm_data['target'].nunique():,} targets"
    )

    # 2. Load SymMap v2.0 metadata & alias maps
    print("[2/5] Loading SymMap v2.0 entity & attribute tables ...")
    smhb = pd.read_excel(f"{RAW_DIR}/symmap/SMHB.xlsx")
    smhb_key = pd.read_excel(f"{RAW_DIR}/symmap/SMHB_key.xlsx")
    smit = pd.read_excel(f"{RAW_DIR}/symmap/SMIT.xlsx")
    smtt = pd.read_excel(f"{RAW_DIR}/symmap/SMTT.xlsx")
    smde = pd.read_excel(f"{RAW_DIR}/symmap/SMDE.xlsx")

    # Build alias -> canonical TCMDATA herb map
    alias_to_canon = {}
    for k, v in MANUAL_HERB_MAP.items():
        if v in tcm_herbs_set:
            alias_to_canon[k] = v

    # From SymMap SMHB_key (aliases of herbs whose Chinese_name is in TCMDATA)
    hid_to_cn = dict(zip(smhb["Herb_id"], smhb["Chinese_name"].astype(str).str.strip()))
    for _, row in smhb_key.iterrows():
        cn = hid_to_cn.get(row["Herb_id"], "")
        ctx = str(row["Field_context"]).strip()
        if cn in tcm_herbs_set and ctx and ctx not in alias_to_canon:
            alias_to_canon[ctx] = cn

    # 3. Parse GB/T 31773-2015 national-standard prescriptions + zhongyi-graph
    print("[3/5] Parsing GB/T 31773 SQL & zhongyi-graph prescriptions ...")
    sql_text = open(
        f"{RAW_DIR}/sources/TCM-Database-Collation-and-Query-System/SQL_Source_Code/SQL_Source_Code_20190830.sql",
        encoding="utf-16",
    ).read()
    df_p = parse_sql_inserts(sql_text, "Prescription")
    df_m = parse_sql_inserts(sql_text, "Medicine")
    df_ma = parse_sql_inserts(sql_text, "Medicine_Alias")
    df_pc = parse_sql_inserts(sql_text, "Prescription_Compatibility")
    df_pf = parse_sql_inserts(sql_text, "PrescriptionFunction")

    # Add GB/T Medicine_Alias mappings
    code_to_med = {}
    for _, r in df_m.iterrows():
        c = str(r["TCM_Code"]).strip()
        mm = str(r["MedicinalMaterial_Name"] or "").strip()
        cm = str(r["Commodity_Name"] or "").strip()
        code_to_med[c] = (mm, cm)
        if mm in tcm_herbs_set and cm and cm not in alias_to_canon:
            alias_to_canon[cm] = mm
        elif cm in tcm_herbs_set and mm and mm not in alias_to_canon:
            alias_to_canon[mm] = cm

    for _, r in df_ma.iterrows():
        c = str(r["TCM_Code"]).strip()
        al = str(r["Medicine_Alias_Name"] or "").strip()
        mm, cm = code_to_med.get(c, ("", ""))
        if mm in tcm_herbs_set and al and al not in alias_to_canon:
            alias_to_canon[al] = mm

    def normalize_herb(raw_name: str):
        if not raw_name:
            return None
        s = re.sub(r"[（(].*?[）)]", "", str(raw_name)).strip()
        s = re.sub(r"\s+", "", s)
        if s in tcm_herbs_set:
            return s
        if s in alias_to_canon:
            return alias_to_canon[s]
        for pref in sorted(PROCESSING_PREFIXES, key=len, reverse=True):
            if s.startswith(pref) and len(s) > len(pref) + 1:
                cand = s[len(pref) :]
                if cand in tcm_herbs_set:
                    return cand
                if cand in alias_to_canon:
                    return alias_to_canon[cand]
        for suf in PROCESSING_SUFFIXES:
            if s.endswith(suf) and len(s) > len(suf) + 1:
                cand = s[: -len(suf)]
                if cand in tcm_herbs_set:
                    return cand
                if cand in alias_to_canon:
                    return alias_to_canon[cand]
        return None

    # Map PrescriptionFunction categories (first 2 digits + subclass of Prescription_Code)
    pf_map = {}
    for _, r in df_pf.iterrows():
        k = f"{str(r['PrescriptionFunctionCategory_Code']).strip()}"
        pf_map[k] = str(r["PrescriptionFunctionCategory_Name"]).strip()

    prescriptions = {}
    p_herb_edges = []

    # Load GB/T prescriptions
    p_herbs_raw = defaultdict(list)
    for _, r in df_pc.iterrows():
        pcode = str(r["Prescription_Code"]).strip()
        tcode = str(r["TCM_Code"]).strip()
        dosage = str(r["Dosage"] or "").strip()
        mm, cm = code_to_med.get(tcode, ("", ""))
        canon = normalize_herb(mm) or normalize_herb(cm)
        p_herbs_raw[pcode].append((mm or cm, canon, dosage))

    gb_matched_edges, gb_total_edges = 0, 0
    for _, r in df_p.iterrows():
        pcode = str(r["Prescription_Code"]).strip()
        pname = str(r["Prescription_Name"]).strip()
        if not pname:
            continue
        herbs_info = p_herbs_raw.get(pcode, [])
        mapped_herbs = []
        for raw_h, canon_h, dosage in herbs_info:
            gb_total_edges += 1
            if canon_h:
                gb_matched_edges += 1
                mapped_herbs.append((canon_h, dosage))
        # Keep formulas with >= 2 aligned herbs (true multi-herb formulas!)
        uniq_herbs = {}
        for h, dos in mapped_herbs:
            if h not in uniq_herbs or (not uniq_herbs[h] and dos):
                uniq_herbs[h] = dos
        if len(uniq_herbs) < 2:
            continue

        pid = f"P_GB_{pcode}"
        cat_code = pcode[2:4] if len(pcode) >= 4 else ""
        prescriptions[pname] = {
            "prescription_id": pid,
            "name_cn": pname,
            "name_pinyin": formula_to_pinyin(pname),
            "source_book": str(r["Prescription_Source"] or "").strip(),
            "function_category": pf_map.get(cat_code, ""),
            "efficacy": str(r["Efficacy"] or "").strip(),
            "indication_cn": str(r["Indication"] or "").strip(),
            "dataset_origin": "GBT31773",
            "num_herbs": len(uniq_herbs),
        }
        for h, dos in uniq_herbs.items():
            p_herb_edges.append((pid, h, dos, "GBT31773"))

    print(
        f"  GB/T 31773 aligned: {len(prescriptions)} formulas | "
        f"herb edge alignment rate: {gb_matched_edges}/{gb_total_edges} "
        f"({100.0 * gb_matched_edges / max(1, gb_total_edges):.1f}%)"
    )

    # Supplement with deduplicated formulas from zhongyi-graph
    zg = json.load(open(f"{RAW_DIR}/sources/zhongyi-graph/data/imports/tcm_structured_graph.json"))
    zg_nodes = {n["id"]: n for n in zg["nodes"]}
    zg_p_herbs = defaultdict(set)
    zg_p_inds = defaultdict(list)
    zg_p_src = {}
    for e in zg["edges"]:
        rel = e.get("relation")
        src, dst = e.get("source", ""), e.get("target", "")
        if rel == "COMPOSED_OF" and src.startswith("prescription:") and dst.startswith("herb:"):
            h_name = zg_nodes.get(dst, {}).get("name", dst.split(":", 1)[-1])
            canon = normalize_herb(h_name)
            if canon:
                zg_p_herbs[src].add(canon)
        elif rel == "TREATS" and src.startswith("prescription:") and dst.startswith("indication:"):
            ind = zg_nodes.get(dst, {}).get("name", dst.split(":", 1)[-1])
            zg_p_inds[src].append(ind)
        elif rel == "FROM_SOURCE" and dst.startswith("source:"):
            zg_p_src[src] = zg_nodes.get(dst, {}).get("name", "")

    added_zg = 0
    for pid_raw, hset in zg_p_herbs.items():
        if len(hset) < 2:
            continue
        raw_name = zg_nodes.get(pid_raw, {}).get("name", pid_raw.split(":", 1)[-1])
        clean_name = re.sub(r"_\d+$", "", raw_name).strip()
        if not clean_name or clean_name in prescriptions:
            continue
        added_zg += 1
        pid = f"P_ZG_{added_zg:04d}"
        prescriptions[clean_name] = {
            "prescription_id": pid,
            "name_cn": clean_name,
            "name_pinyin": formula_to_pinyin(clean_name),
            "source_book": zg_p_src.get(pid_raw, ""),
            "function_category": "",
            "efficacy": "",
            "indication_cn": "；".join(sorted(set(zg_p_inds.get(pid_raw, [])))),
            "dataset_origin": "ZhongyiGraph",
            "num_herbs": len(hset),
        }
        for h in sorted(hset):
            p_herb_edges.append((pid, h, "", "ZhongyiGraph"))

    df_presc = pd.DataFrame(list(prescriptions.values()))
    df_ph = pd.DataFrame(
        p_herb_edges, columns=["prescription_id", "herb_cn", "dosage", "origin"]
    ).drop_duplicates(subset=["prescription_id", "herb_cn"])
    print(
        f"  Total unified prescriptions: {len(df_presc)} (+{added_zg} from ZhongyiGraph) | "
        f"P-H edges: {len(df_ph):,} | active unique herbs: {df_ph['herb_cn'].nunique()}"
    )

    # 4. Build Herb, Ingredient, Target tables & H-I, I-T edges (restricted to active herbs)
    print("[4/5] Building aligned Herb, Ingredient, Target, and STRING PPI tables ...")
    active_herbs = set(df_ph["herb_cn"].unique())
    sub_tcm = tcm_data[tcm_data["Herb_cn_name"].isin(active_herbs)].copy()

    # Herb attributes from SymMap SMHB + TCMDATA
    smhb["cn_clean"] = smhb["Chinese_name"].astype(str).str.strip()
    smhb_dedup = smhb.drop_duplicates(subset=["cn_clean"]).set_index("cn_clean")
    tcm_herb_meta = (
        sub_tcm[["Herb_cn_name", "Herb_en_name", "Herb_pinyin_name"]]
        .drop_duplicates(subset=["Herb_cn_name"])
        .set_index("Herb_cn_name")
    )

    herb_rows = []
    for h in sorted(active_herbs):
        en = str(tcm_herb_meta.loc[h, "Herb_en_name"]) if h in tcm_herb_meta.index else ""
        py = str(tcm_herb_meta.loc[h, "Herb_pinyin_name"]) if h in tcm_herb_meta.index else ""
        if h in smhb_dedup.index:
            sr = smhb_dedup.loc[h]
            prop_cn = str(sr["Properties_Chinese"]) if pd.notna(sr["Properties_Chinese"]) else ""
            prop_en = str(sr["Properties_English"]) if pd.notna(sr["Properties_English"]) else ""
            mer_cn = str(sr["Meridians_Chinese"]) if pd.notna(sr["Meridians_Chinese"]) else ""
            mer_en = str(sr["Meridians_English"]) if pd.notna(sr["Meridians_English"]) else ""
            cls_cn = str(sr["Class_Chinese"]) if pd.notna(sr["Class_Chinese"]) else ""
            cls_en = str(sr["Class_English"]) if pd.notna(sr["Class_English"]) else ""
            sm_id = f"SMHB{int(sr['Herb_id']):05d}"
        else:
            prop_cn = prop_en = mer_cn = mer_en = cls_cn = cls_en = sm_id = ""
        herb_rows.append(
            {
                "herb_cn": h,
                "herb_pinyin": py,
                "herb_en": en,
                "symmap_id": sm_id,
                "properties_cn": prop_cn,
                "properties_en": prop_en,
                "meridians_cn": mer_cn,
                "meridians_en": mer_en,
                "class_cn": cls_cn,
                "class_en": cls_en,
            }
        )
    df_herbs = pd.DataFrame(herb_rows)

    # Ingredients enriched with SymMap SMIT (OB_score, PubChem_CID, MW)
    def safe_first_float(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip().split("|")[0].strip()
        try:
            return float(s)
        except ValueError:
            return np.nan

    smit["mol_low"] = smit["Molecule_name"].astype(str).str.strip().str.lower()
    smit["ob_num"] = smit["OB_score"].map(safe_first_float)
    smit_dedup = (
        smit.sort_values(by=["ob_num"], ascending=False, na_position="last")
        .drop_duplicates(subset=["mol_low"])
        .set_index("mol_low")
    )
    active_mols = sorted(sub_tcm["molecule"].unique())
    mol_rows = []
    for idx, mol in enumerate(active_mols):
        ml = mol.lower()
        if ml in smit_dedup.index:
            sr = smit_dedup.loc[ml]
            ob = safe_first_float(sr["OB_score"])
            mw = safe_first_float(sr["Molecule_weight"])
            cid = str(sr["PubChem_CID"]).strip().split("|")[0].split(".")[0] if pd.notna(sr["PubChem_CID"]) else ""
            cas = str(sr["CAS_id"]).strip() if pd.notna(sr["CAS_id"]) else ""
        else:
            ob, mw, cid, cas = np.nan, np.nan, "", ""
        mol_rows.append(
            {
                "ingredient_id": f"ING_{idx:05d}",
                "molecule_name": mol,
                "pubchem_cid": cid,
                "cas_id": cas,
                "ob_score": ob,
                "mol_weight": mw,
            }
        )
    df_ings = pd.DataFrame(mol_rows)
    mol_to_id = dict(zip(df_ings["molecule_name"], df_ings["ingredient_id"]))

    # H-I and I-T edges
    df_hi = (
        sub_tcm[["Herb_cn_name", "molecule"]]
        .drop_duplicates()
        .assign(ingredient_id=lambda d: d["molecule"].map(mol_to_id))
        .rename(columns={"Herb_cn_name": "herb_cn"})[["herb_cn", "ingredient_id"]]
    )
    df_it = (
        sub_tcm[["molecule", "target", "entrez_id"]]
        .drop_duplicates(subset=["molecule", "target"])
        .assign(ingredient_id=lambda d: d["molecule"].map(mol_to_id))
        .rename(columns={"target": "gene_symbol"})[["ingredient_id", "gene_symbol", "entrez_id"]]
    )

    # Targets enriched with SymMap SMTT (UniProt, PDB, Ensembl)
    smtt["sym_clean"] = smtt["Gene_symbol"].astype(str).str.strip()
    smtt_dedup = smtt.drop_duplicates(subset=["sym_clean"]).set_index("sym_clean")
    active_genes = sorted(df_it["gene_symbol"].unique())
    gene_entrez_map = dict(zip(df_it["gene_symbol"], df_it["entrez_id"]))

    # Extract STRING v12 human PPI from string_human_ppi.rda
    ppi_obj = rdata.conversion.convert(
        rdata.parser.parse_file(f"{RAW_DIR}/sources/TCMDATA/data/string_human_ppi.rda")
    )["string_human_ppi"]
    v_names = [str(x).strip() for x in ppi_obj[8][2]["name"]]
    src_idx = ppi_obj[2].astype(int)
    dst_idx = ppi_obj[3].astype(int)
    scores = ppi_obj[8][3]["combined_score"]
    active_gene_set = set(active_genes)

    # Load Jensen Lab DISEASES (curated knowledge + TIGA experiments + high-conf integrated >= 3.0)
    print("  Loading Jensen Lab DISEASES & Official DOID ontology ...")
    doid_terms = parse_doid_obo(f"{RAW_DIR}/diseases_db/doid.obo")
    # Exclude overly generic top-level DOID roots (depth 0-1 in ontology)
    ROOT_DOIDS = {
        "DOID:4", "DOID:7", "DOID:14566", "DOID:0050117", "DOID:150", "DOID:0014667",
        "DOID:630", "DOID:225", "DOID:162", "DOID:0080015", "DOID:17", "DOID:74",
        "DOID:1287", "DOID:77", "DOID:28", "DOID:1579", "DOID:863", "DOID:2914",
        "DOID:16", "DOID:18", "DOID:0060073", "DOID:0060072", "DOID:0050739",
    }

    dt_edges = {}  # (doid, gene_symbol) -> (score, source)
    # 1) Curated knowledge channel (UniProtKB / MedlinePlus / AmyCo)
    df_dk = pd.read_csv(
        f"{RAW_DIR}/diseases_db/human_disease_knowledge_filtered.tsv",
        sep="\t", header=None,
        names=["ensp", "gene_symbol", "doid", "disease_name", "db", "evidence", "score"],
    )
    for r in df_dk.itertuples(index=False):
        g, did, sc = str(r.gene_symbol).strip(), str(r.doid).strip(), float(r.score)
        if did not in ROOT_DOIDS and sc >= 3.0:
            dt_edges[(did, g)] = (max(sc, dt_edges.get((did, g), (0.0, ""))[0]), "curated")

    # 2) Experimental GWAS/TIGA channel
    df_de = pd.read_csv(
        f"{RAW_DIR}/diseases_db/human_disease_experiments_filtered.tsv",
        sep="\t", header=None,
        names=["ensp", "gene_symbol", "doid", "disease_name", "db", "info", "score"],
    )
    for r in df_de.itertuples(index=False):
        g, did, sc = str(r.gene_symbol).strip(), str(r.doid).strip(), float(r.score)
        if did not in ROOT_DOIDS and sc >= 1.5:
            prev = dt_edges.get((did, g))
            if prev is None or sc > prev[0]:
                dt_edges[(did, g)] = (sc, "experimental")

    # 3) High-confidence integrated channel (score >= 3.2, filters noisy text-mining!)
    for chunk in pd.read_csv(
        f"{RAW_DIR}/diseases_db/human_disease_integrated_full.tsv",
        sep="\t", header=None,
        names=["ensp", "gene_symbol", "doid", "disease_name", "score"],
        chunksize=500_000,
    ):
        sub = chunk[(chunk["score"] >= 3.2) & (~chunk["doid"].isin(ROOT_DOIDS))]
        for r in sub.itertuples(index=False):
            g, did, sc = str(r.gene_symbol).strip(), str(r.doid).strip(), float(r.score)
            prev = dt_edges.get((did, g))
            if prev is None or sc > prev[0]:
                dt_edges[(did, g)] = (sc, "integrated_high")

    df_dp = pd.DataFrame(
        [(did, g, sc, src) for (did, g), (sc, src) in dt_edges.items()],
        columns=["doid", "gene_symbol", "confidence", "source"],
    )

    # Load Reactome Human Pathways (Homo sapiens only)
    pw_rows = []
    reactome_path = f"{RAW_DIR}/reactome/NCBI2Reactome.txt"
    if os.path.exists(reactome_path) and os.path.getsize(reactome_path) > 1000:
        entrez_to_sym = {}
        for r in smtt.itertuples(index=False):
            if pd.notna(r.NCBI_id) and pd.notna(r.Gene_symbol):
                eid_s = str(r.NCBI_id).strip().split("|")[0].split(".")[0]
                if eid_s.isdigit():
                    entrez_to_sym[eid_s] = str(r.Gene_symbol).strip()
        for g, eid in gene_entrez_map.items():
            if eid and eid != "nan":
                entrez_to_sym[str(eid).split(".")[0]] = g
        with open(reactome_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 6 and parts[5] == "Homo sapiens":
                    eid, rid, pw_name = parts[0].strip(), parts[1].strip(), parts[3].strip()
                    sym = entrez_to_sym.get(eid)
                    if sym:
                        pw_rows.append((rid, pw_name, sym))
    df_pw = pd.DataFrame(pw_rows, columns=["reactome_id", "pathway_name", "gene_symbol"]).drop_duplicates()

    all_genes = active_gene_set | set(df_dp["gene_symbol"].unique())
    ppi_rows = []
    for u, v, sc in zip(src_idx, dst_idx, scores):
        gu, gv = v_names[u], v_names[v]
        if gu in all_genes and gv in all_genes and gu != gv and float(sc) >= 700.0:
            a, b = (gu, gv) if gu < gv else (gv, gu)
            ppi_rows.append((a, b, float(sc)))
    df_ppi = pd.DataFrame(ppi_rows, columns=["gene_a", "gene_b", "combined_score"]).drop_duplicates(
        subset=["gene_a", "gene_b"]
    )

    target_rows = []
    for g in sorted(all_genes):
        entrez = gene_entrez_map.get(g, "")
        uniprot = pdb = ens = ""
        if g in smtt_dedup.index:
            sr = smtt_dedup.loc[g]
            if not entrez and pd.notna(sr["NCBI_id"]):
                entrez = str(sr["NCBI_id"]).strip().split("|")[0].split(".")[0]
            uniprot = str(sr["UniProt_id"]) if pd.notna(sr["UniProt_id"]) else ""
            pdb = str(sr["PDB_id"]) if pd.notna(sr["PDB_id"]) else ""
            ens = str(sr["Ensembl_id"]) if pd.notna(sr["Ensembl_id"]) else ""
        target_rows.append(
            {
                "gene_symbol": g,
                "entrez_id": entrez,
                "uniprot_id": uniprot,
                "ensembl_id": ens,
                "pdb_id": pdb,
                "in_tcm_targets": int(g in active_gene_set),
            }
        )
    df_targets = pd.DataFrame(target_rows)

    # 5. Build canonical Disease table (DOID linked to >= 2 targets + Official DOID->MeSH/ICD10/UMLS)
    print("[5/5] Aligning Jensen DISEASES DOID <-> MeSH/UMLS/ICD10 crosswalk ...")
    smde["name_low"] = smde["Disease_Name"].astype(str).str.strip().str.lower()
    smde_dedup = (
        smde.dropna(subset=["MeSH_id"])
        .drop_duplicates(subset=["name_low"])
        .set_index("name_low")
    )

    df_dp_valid = df_dp[df_dp["gene_symbol"].isin(all_genes)].copy()
    d_counts = df_dp_valid.groupby("doid")["gene_symbol"].nunique()
    valid_doids = sorted(d_counts[d_counts >= 2].index)
    valid_doid_set = set(valid_doids)
    df_dp_valid = df_dp_valid[df_dp_valid["doid"].isin(valid_doid_set)].copy()

    dis_rows = []
    for idx, did in enumerate(valid_doids):
        term = doid_terms.get(did, {})
        dname = term.get("name", did)
        meshes = list(term.get("mesh", []))
        umls = list(term.get("umls", []))
        icd10 = list(term.get("icd10", []))
        syns = list(term.get("synonyms", []))
        if not meshes and dname.lower() in smde_dedup.index:
            meshes.append(str(smde_dedup.loc[dname.lower(), "MeSH_id"]))
        dis_rows.append(
            {
                "disease_idx": idx,
                "doid": did,
                "disease_name": dname,
                "mesh_ids": "|".join(sorted(set(meshes))),
                "umls_ids": "|".join(sorted(set(umls))),
                "icd10_ids": "|".join(sorted(set(icd10))),
                "synonyms": "|".join(syns[:8]),
                "num_targets": int(d_counts[did]),
            }
        )
    dis_meta = pd.DataFrame(dis_rows)
    doid_to_idx = dict(zip(dis_meta["doid"], dis_meta["disease_idx"]))
    df_dp_valid["disease_idx"] = df_dp_valid["doid"].map(doid_to_idx)

    # Filter pathway-protein to active targets
    df_pw_valid = df_pw[df_pw["gene_symbol"].isin(all_genes)].drop_duplicates(
        subset=["reactome_id", "gene_symbol"]
    )

    # Save all clean standardized tables
    df_presc.to_csv(f"{OUT_DIR}/prescriptions.tsv", sep="\t", index=False)
    df_herbs.to_csv(f"{OUT_DIR}/herbs.tsv", sep="\t", index=False)
    df_ings.to_csv(f"{OUT_DIR}/ingredients.tsv", sep="\t", index=False)
    df_targets.to_csv(f"{OUT_DIR}/targets.tsv", sep="\t", index=False)
    dis_meta.to_csv(f"{OUT_DIR}/diseases.tsv", sep="\t", index=False)

    df_ph.to_csv(f"{OUT_DIR}/edges_prescription_herb.tsv", sep="\t", index=False)
    df_hi.to_csv(f"{OUT_DIR}/edges_herb_ingredient.tsv", sep="\t", index=False)
    df_it.to_csv(f"{OUT_DIR}/edges_ingredient_target.tsv", sep="\t", index=False)
    df_ppi.to_csv(f"{OUT_DIR}/edges_target_ppi.tsv", sep="\t", index=False)
    df_dp_valid[["disease_idx", "doid", "gene_symbol", "confidence", "source"]].drop_duplicates(
        subset=["disease_idx", "gene_symbol"]
    ).to_csv(f"{OUT_DIR}/edges_disease_target.tsv", sep="\t", index=False)
    df_pw_valid[["reactome_id", "pathway_name", "gene_symbol"]].to_csv(
        f"{OUT_DIR}/edges_pathway_target.tsv", sep="\t", index=False
    )

    print("\n=== Clean Real TCMHIN + PPI Backbone Summary ===")
    print(f"  Prescriptions (P): {len(df_presc):,}")
    print(f"  Herbs         (H): {len(df_herbs):,} (SymMap TCM attributes: {(df_herbs['properties_cn'] != '').sum()})")
    print(f"  Ingredients   (I): {len(df_ings):,} (w/ SymMap OB_score: {df_ings['ob_score'].notna().sum()})")
    print(f"  Targets       (T): {len(df_targets):,} (TCM targets: {len(active_gene_set):,})")
    print(f"  Diseases      (D): {len(dis_meta):,} (MeSH matched: {(dis_meta['mesh_ids'] != '').sum():,})")
    print(f"  Edges P-H        : {len(df_ph):,}")
    print(f"  Edges H-I        : {len(df_hi):,}")
    print(f"  Edges I-T        : {len(df_it):,}")
    print(f"  Edges T-T (PPI)  : {len(df_ppi):,} (STRING score >= 700)")
    print(f"  Edges D-T        : {len(df_dp_valid[['disease_idx','gene_symbol']].drop_duplicates()):,} (Jensen DISEASES curated/high-conf)")
    print(f"  Edges PW-T       : {len(df_pw_valid):,} (Reactome human pathways)")


if __name__ == "__main__":
    main()
