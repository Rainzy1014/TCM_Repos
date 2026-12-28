# Stage 11C 研究级（1 研究 = 1 行）双语原文核验表（WF-1L vs Herb-IDF kNN）

> 本表已彻底修复 `stage9f` 跨研究保守合并 Bug（不再因 CNKI 存在加减方而覆盖已确认的英文原方研究），每条阳性均绑定单一真实文献 ID 及原始缓存中的逐字引文。
> 研究级双模型一致性：是否合格 $\kappa = 0.834$；合格研究中是否未加减原方 $\kappa = 0.975$；逐字原文子串命中率：`301/301`（`100.0%`）。

## 一、核心终点汇总（30 首经典方，研究级重构后）

| 终点 | WF-1L | 对照 | 差值/10 | 95% CI | Wilcoxon p | 精确符号翻转 p |
|---|---:|---:|---:|---|---:|---:|
| WF vs kNN：双语全部独占命中 | 55 | 33 | +0.733 | [+0.300, +1.233] | 0.00604 | 0.00614 |
| WF vs kNN：**双语未加减原方命中** | 50 | 27 | +0.767 | [+0.333, +1.267] | 0.00358 | 0.00337 |
| WF vs kNN：双语原方-动物体内（最高层级） | 34 | 19 | +0.500 | [+0.033, +0.967] | 0.04246 | 0.06592 |
| WF vs kNN：双语原方-人体临床（最高层级） | 16 | 8 | +0.267 | [-0.033, +0.567] | 0.15649 | 0.15649 |
| WF vs kNN：双语仅加减/合方命中 | 5 | 6 | -0.033 | [-0.233, +0.200] | 1.00000 | 1.00000 |
| WF vs kNN：双语原方（同分支同文献去重） | 49 | 27 | +0.733 | [+0.300, +1.200] | 0.00422 | 0.00410 |
| WF vs kNN：双语原方（全部分歧判不利 WF） | 50 | 27 | +0.767 | [+0.333, +1.267] | 0.00358 | 0.00337 |
| WF vs PH-1L：双语全部独占命中 | 17 | 12 | +0.167 | [-0.200, +0.533] | 0.48242 | 0.48633 |
| WF vs PH-1L：双语未加减原方命中 | 16 | 9 | +0.233 | [-0.100, +0.600] | 0.25293 | 0.29199 |

## 二、全部双语独占阳性逐条清单（WF vs kNN，按组别排序）

| # | 侧别 | 方剂 | 候选疾病 | 原方? | 最高证据 | 最早合格年 | 代表文献 ID | 原文逐字匹配? | 原文片段 |
|---:|---|---|---|:---:|---|---:|---|:---:|---|
| 1 | WF-1L | 二仙汤 | hypertension | 原方 | animal_invivo | 1995 | `CNKI:时珍国医国药 2025 | 二仙汤对去势高血压大鼠血管内皮舒张功能` | 是 | 二仙汤对去势高血压大鼠血管内皮舒张功能与GPER信号的影响 |
| 2 | WF-1L | 二仙汤 | male infertility | 原方 | animal_invivo | 2024 | `CNKI:中国医院药学杂志 2024 | 二仙汤对少弱精子症小鼠Keap1/` | 是 | 二仙汤对少弱精子症小鼠生精功能和精子质量的影响及其作用机制 |
| 3 | WF-1L | 二仙汤 | infertility | 原方 | animal_invivo | 1996 | `PMID:34272346` | 是 | Er-Xian decoction exhibits protective activity in a rat model of asthenospe |
| 4 | WF-1L | 六味地黄丸 | lung cancer | 原方 | human_clinical | 1999 | `CNKI:白求恩医科大学学报 1999 | 六味地黄丸在晚期肺癌治疗中的应用` | 是 | 化疗结合中医药治疗能提高患者生存质量，延长其生存期 |
| 5 | WF-1L | 六味地黄丸 | coronary artery disease | 原方 | human_clinical | 1993 | `CNKI:中成药 1993 | 六味地黄丸对冠心病患者血液流变学的影响` | 是 | 六味地黄丸对冠心病患者血液流变学的影响 |
| 6 | WF-1L | 六味地黄丸 | liver disease | 原方 | animal_invivo | 2017 | `CNKI:南京中医药大学学报 2017 | 六味地黄丸抑制巨噬细胞激活抗肝纤` | 是 | 六味地黄丸对四氯化碳（CCl4）小鼠肝纤维化过程中巨噬细胞激活的影响 |
| 7 | WF-1L | 半夏泻心汤 | metabolic dysfunction-associated steatotic liver disease | 原方 | animal_invivo | 2020 | `CNKI:中国免疫学杂志 2026 | 半夏泻心汤调控TLR4/NF-κB通` | 是 | 半夏泻心汤调控TLR4/NF-κB通路改善代谢相关脂肪性肝病大鼠 |
| 8 | WF-1L | 半夏泻心汤 | gastric ulcer | 原方 | animal_invivo | 1998 | `PMID:9575480` | 是 | Protective effects of Hange-shashin-to on water-immersion restraint stress- |
| 9 | WF-1L | 半夏泻心汤 | liver disease | 原方 | animal_invivo | 2022 | `PMID:35908522` | 是 | Ban-xia-xie-xin-tang ameliorates hepatic steatosis by regulating Cidea and  |
| 10 | WF-1L | 半夏泻心汤 | colorectal cancer | 原方 | human_clinical | 2023 | `CNKI:时珍国医国药 2023 | 半夏泻心汤保留灌肠治疗转移性结肠癌并发` | 是 | 治疗组(n=50例)给予半夏泻心汤保留灌肠和西医常规治疗 |
| 11 | WF-1L | 四逆散 | colitis | 原方 | animal_invivo | 1997 | `PMID:19733696` | 是 | Si-Ni-San and glycyrrhizin significantly ameliorated TNBS-induced colitis |
| 12 | WF-1L | 四逆散 | gastric ulcer | 原方 | animal_invivo | 2012 | `PMID:41864553` | 是 | To evaluate the protective effects of SNS on SGU in mice |
| 13 | WF-1L | 四逆散 | pancreatitis | 原方 | animal_invivo | 2011 | `PMID:21234610` | 是 | Sinisan against chronic pancreatitis (CP) in rats |
| 14 | WF-1L | 四逆散 | obesity | 原方 | animal_invivo | 2023 | `PMID:36334816` | 是 | The high-fat diet (HFD)-induced obesity mouse model was established to eval |
| 15 | WF-1L | 安宫牛黄丸 | congestive heart failure | 原方 | animal_invivo | 2021 | `CNKI:中国中药杂志 2021 | 安宫牛黄丸抗心力衰竭作用的跨尺度多向药` | 是 | 建立异丙肾上腺素诱导的小鼠心力衰竭模型，给予安宫牛黄丸灌胃1周 |
| 16 | WF-1L | 小柴胡汤 | cholestasis | 原方 | animal_invivo | 2004 | `PMID:15315258` | 是 | TJ-9 significantly reduced cholestasis in rats with BDL |
| 17 | WF-1L | 小柴胡汤 | anxiety disorder | 原方 | animal_invivo | 2016 | `PMID:27746334` | 是 | chronic corticosterone (CORT)-induced mouse model of anxiety/depression |
| 18 | WF-1L | 小柴胡汤 | gastritis | 原方 | human_clinical | 1992 | `CNKI:吉林中医药 1995 | 小柴胡汤治疗慢性胃炎28例` | 是 | 用小柴胡汤治疗慢性胃炎，疗效较为满意 |
| 19 | WF-1L | 左金丸 | colorectal cancer | 原方 | animal_invivo | 2025 | `PMID:41021279` | 是 | A CT26 cell-induced CRC tumor-bearing mouse model in this study was establi |
| 20 | WF-1L | 当归芍药散 | anemia | 原方 | human_clinical | 2003 | `PMID:14513774` | 是 | Toki-shakuyaku-san" and an oral iron preparation in the treatment of hypoch |
| 21 | WF-1L | 桂枝茯苓丸 | rheumatoid arthritis | 原方 | human_clinical | 2006 | `PMID:16951720` | 是 | administered KBG (12 g per day) for 12 weeks in addition to continuing othe |
| 22 | WF-1L | 桂枝茯苓丸 | obesity | 原方 | animal_invivo | 2015 | `PMID:25793003` | 是 | Effect of keishibukuryogan on genetic and dietary obesity models. |
| 23 | WF-1L | 犀黄丸 | pancreatic cancer | 原方 | human_clinical | 2010 | `CNKI:中成药 2010 | 西黄丸联合吉西他滨对中晚期胰腺癌临床受益的疗` | 是 | 西黄丸联合吉西他滨对中晚期胰腺癌临床受益的疗效分析 |
| 24 | WF-1L | 犀黄丸 | adenocarcinoma | 原方 | human_clinical | 2010 | `CNKI:中成药 2010 | 西黄丸联合吉西他滨对中晚期胰腺癌临床受益的疗` | 是 | 将我院32例中晚期胰腺癌患者随机分为A组与B组 |
| 25 | WF-1L | 犀黄丸 | carcinoma | 原方 | animal_invivo | 2021 | `PMID:34182475` | 是 | XHW inhibited the growth of LLC in a syngeneic mouse model |
| 26 | WF-1L | 犀黄丸 | liver cancer | 原方 | human_clinical | 2010 | `CNKI:中华中医药杂志 2010 | 西黄丸治疗晚期原发性肝癌23例疗效观` | 是 | 观察西黄丸治疗晚期原发性肝癌的临床疗效 |
| 27 | WF-1L | 玉屏风散 | chronic obstructive pulmonary disease | 原方 | human_clinical | 2007 | `PMID:30323581` | 是 | Effects of YuPingFeng granules on acute exacerbations of COPD |
| 28 | WF-1L | 玉屏风散 | influenza | 原方 | animal_invivo | 2010 | `PMID:41293785` | 是 | mouse model of influenza virus infection |
| 29 | WF-1L | 生脉散 | breast cancer | 原方 | animal_invivo | 2022 | `CNKI:中国新药杂志 2022 | 生脉饮改善多柔比星对乳腺癌小鼠的治疗作` | 是 | 生脉饮与多柔比星（doxorubicin, DOX）联合应用对耐DOX乳腺癌小鼠的治疗作用 |
| 30 | WF-1L | 生脉散 | atherosclerosis | 原方 | animal_invivo | 2021 | `PMID:34044080` | 是 | a mouse atherosclerosis model |
| 31 | WF-1L | 生脉散 | obesity | 原方 | animal_invivo | 2024 | `PMID:39163753` | 是 | Shengmai San formula alleviates high-fat diet-induced obesity in mice |
| 32 | WF-1L | 芍药甘草汤 | infertility | 原方 | human_clinical | 1988 | `CNKI:中国中西医结合杂志 2003 | 芍药甘草汤治疗高泌乳素血症型女性` | 是 | 芍药甘草汤治疗高泌乳素血症型女性不孕症临床观察 |
| 33 | WF-1L | 芍药甘草汤 | migraine | 原方 | animal_invivo | 2023 | `PMID:37315643` | 是 | Shaoyao Gancao decoction alleviates the central hyperalgesia of recurrent N |
| 34 | WF-1L | 茵陈蒿汤 | pancreatitis | 原方 | animal_invivo | 2011 | `CNKI:中国实验诊断学 2011 | 茵陈蒿汤对急性胰腺炎小鼠胰腺组织病理` | 是 | 茵陈蒿汤对急性胰腺炎(AP)小鼠胰腺组织的影响 |
| 35 | WF-1L | 血府逐瘀汤 | Alzheimer's disease | 原方 | animal_invivo | 2017 | `PMID:28743670` | 是 | Xuefu Zhuyu decoction ameliorates obesity, hepatic steatosis, neuroinflamma |
| 36 | WF-1L | 血府逐瘀汤 | dermatitis | 原方 | human_clinical | 1999 | `CNKI:四川中医 1999 | 血府逐瘀汤治疗色素性紫癜性苔藓样皮炎` | 是 | 血府逐瘀汤治疗色素性紫癜性苔藓样皮炎 |
| 37 | WF-1L | 血府逐瘀汤 | migraine | 原方 | human_clinical | 2005 | `CNKI:时珍国医国药 2005 | 血府逐瘀汤治疗偏头痛38例` | 是 | 将78例偏头痛患者随机分为治疗组38例,对照组40例,连续用药3个月 |
| 38 | WF-1L | 血府逐瘀汤 | obesity | 原方 | animal_invivo | 2007 | `PMID:28743670` | 是 | Xuefu Zhuyu decoction ameliorates obesity, hepatic steatosis, neuroinflamma |
| 39 | WF-1L | 补中益气汤 | liver cirrhosis | 原方 | human_clinical | 2004 | `CNKI:上海中医药杂志 2004 | 补中益气汤合西药治疗肝硬化低蛋白血症` | 是 | 以中药补中益气汤合西药治疗肝硬化低蛋白血症 |
| 40 | WF-1L | 补中益气汤 | pneumonia | 原方 | human_clinical | 2007 | `CNKI:中药材 2022 | 补中益气汤联合西医常规疗法治疗重症肺炎的临床` | 是 | 观察组在对照组的基础上加用补中益气汤 |
| 41 | WF-1L | 补肾活血汤 | breast cancer | 原方 | animal_invivo | 2022 | `CNKI:中国实验方剂学杂志 2022 | 补肾活血汤对乳腺癌骨转移模型裸鼠` | 是 | 补肾活血汤对乳腺癌骨转移模型裸鼠细胞凋亡及B细胞淋巴瘤-2(Bcl-2)相关X蛋白(Bax)/Bcl-2 |
| 42 | WF-1L | 补肾活血汤 | type 2 diabetes mellitus | 原方 | animal_invivo | 2018 | `PMID:29867568` | 是 | KKAy mice, a genetic model of type 2 diabetes with obesity and insulin resi |
| 43 | WF-1L | 通窍活血汤 | Alzheimer's disease | 原方 | animal_invivo | 2020 | `PMID:33121058` | 是 | This study aimed to explore the therapeutic effects of THD on atheroscleros |
| 44 | WF-1L | 通窍活血汤 | breast cancer | 原方 | animal_invivo | 2026 | `PMID:41770496` | 是 | We established an in vivo breast cancer hypoxia model |
| 45 | WF-1L | 通窍活血汤 | atherosclerosis | 原方 | animal_invivo | 2020 | `PMID:33121058` | 是 | THD attenuated lipid deposition in the aorta and the brain |
| 46 | WF-1L | 黄连温胆汤 | atherosclerosis | 原方 | animal_invivo | 2022 | `CNKI:中国老年学杂志 2022 | 黄连温胆汤调控NLRP3炎症小体抗动` | 是 | 观察黄连温胆汤抗ApoE-/-小鼠动脉粥样硬化的干预效应 |
| 47 | WF-1L | 黄连温胆汤 | obesity | 原方 | animal_invivo | 2025 | `PMID:40795588` | 是 | reductions in obesity, hyperglycemia, hyperlipidemia |
| 48 | WF-1L | 黄连解毒汤 | metabolic dysfunction-associated steatotic liver disease | 原方 | animal_invivo | 2021 | `CNKI:中国中医基础医学杂志 2021 | 黄连解毒汤调控肠道菌群抗apo` | 是 | 治疗组同时给予黄连解毒汤或阿托伐他汀干预 |
| 49 | WF-1L | 黄连解毒汤 | chronic obstructive pulmonary disease | 原方 | animal_invivo | 2017 | `PMID:28216440` | 是 | against chronic obstructive pulmonary disease induced by cigarette smoke an |
| 50 | WF-1L | 龙胆泻肝汤 | infertility | 原方 | human_clinical | 2014 | `CNKI:中国实验方剂学杂志 2019 | 龙胆泻肝汤治疗湿热瘀结型盆腔炎性` | 是 | 观察组给予龙胆泻肝汤联合抗生素治疗,两组均连续治疗6周 |
| 51 | WF-1L | 小柴胡汤 | chronic obstructive pulmonary disease | 加减/合方 | human_clinical | 2022 | `CNKI:时珍国医国药 2022 | 小柴胡汤合桂枝茯苓丸治疗慢性阻塞性肺疾` | 是 | 小柴胡汤合桂枝茯苓丸治疗慢性阻塞性肺疾病急性加重期的临床研究 |
| 52 | WF-1L | 白头翁汤 | kidney disease | 加减/合方 | human_clinical | 2003 | `CNKI:陕西中医 2003 | 加味白头翁汤为主治疗急性肾盂肾炎32例` | 是 | 采用加味白头翁汤 (白头翁、黄连、黄柏、秦皮、车前草、白花蛇草等 )随症加减 |
| 53 | WF-1L | 膈下逐瘀汤 | stomach cancer | 加减/合方 | animal_invivo | 2024 | `PMID:38195483` | 是 | Modified GZT inhibited GC tumor growth and reduced metastasis |
| 54 | WF-1L | 芍药甘草汤 | osteoporosis | 加减/合方 | human_clinical | 2010 | `CNKI:中国老年学杂志 2010 | 静脉注射钙剂与加减芍药甘草汤治疗老年` | 是 | 静脉注射钙剂与加减芍药甘草汤治疗老年骨质疏松性腰背疼痛50例 |
| 55 | WF-1L | 芍药甘草汤 | dermatitis | 加减/合方 | animal_invivo | 2020 | `CNKI:中国实验方剂学杂志 2020 | 基于芍药甘草汤的4种中药润肤霜对` | 是 | 探讨4种中药润肤霜对2,4-二硝基氟苯（DNFB）致特应性皮炎小鼠的治疗作用及机制 |
| 56 | kNN | 六味地黄丸 | depressive disorder | 原方 | human_clinical | 2005 | `PMID:16194267` | 是 | TJ-7 or TJ-87 was added to the previous regimen for 4 weeks |
| 57 | kNN | 半夏泻心汤 | Alzheimer's disease | 原方 | animal_invivo | 2018 | `PMID:29873261` | 是 | effects of Banxia Xiexin decoction (BXD) on cognitive deficits in APPswe/PS |
| 58 | kNN | 半夏泻心汤 | depressive disorder | 原方 | animal_invivo | 2004 | `CNKI:中国实验方剂学杂志 2013 | 半夏泻心汤抗抑郁作用实验研究` | 是 | 探讨中药经方半夏泻心汤(BXT)抗抑郁作用 |
| 59 | kNN | 安宫牛黄丸 | pneumonia | 原方 | human_clinical | 2017 | `CNKI:辽宁中医杂志 2017 | 安宫牛黄丸辅助病毒唑对小儿急性重症病毒` | 是 | 研究组予以安宫牛黄丸辅助病毒唑治疗 |
| 60 | kNN | 小柴胡汤 | Alzheimer's disease | 原方 | animal_invivo | 2020 | `PMID:33898246` | 是 | SST has preventive effects on memory impairment and neuronal cell changes |
| 61 | kNN | 小柴胡汤 | lung cancer | 原方 | human_clinical | 2000 | `CNKI:中华中医药学刊 2016 | 小柴胡汤辅助化疗对晚期肺癌患者炎性因` | 是 | 观察组患者接受小柴胡汤辅助化疗,比较两组炎性因子、免疫功能、治疗效果、不良反应 |
| 62 | kNN | 小柴胡汤 | asthma | 原方 | human_clinical | 1992 | `CNKI:国际中医中药杂志 1992 | 324 小柴胡汤治疗支气管哮喘的临` | 是 | 治疗类固醇依赖型重症难治性哮喘为主的患者28例, 显效4例, 有效14例, 有效率64.3% |
| 63 | kNN | 当归芍药散 | polycystic ovary syndrome | 原方 | animal_invivo | 2011 | `PMID:41585802` | 是 | Amelioration of polycystic ovarian morphology by Tokishakuyakusan in a PCOS |
| 64 | kNN | 当归芍药散 | osteoarthritis | 原方 | animal_invivo | 2017 | `PMID:29348767` | 是 | DJY and DJH prevented this damage and proteoglycan loss |
| 65 | kNN | 桂枝茯苓丸 | atherosclerosis | 原方 | animal_invivo | 1999 | `PMID:10353155` | 是 | Keishi-bukuryo-gan prevents the progression of atherosclerosis in cholester |
| 66 | kNN | 桂枝茯苓丸 | kidney disease | 原方 | animal_invivo | 2003 | `PMID:12631415` | 是 | its effect on the progression of diabetic nephropathy in experimental rats  |
| 67 | kNN | 生脉散 | lung non-small cell carcinoma | 原方 | animal_invivo | 2026 | `PMID:41887692` | 是 | assessed in a mouse model bearing subcutaneous A549 cell xenograft |
| 68 | kNN | 芍药甘草汤 | ulcerative colitis | 原方 | animal_invivo | 2023 | `PMID:37226187` | 是 | A UC mouse model was established by the administration of dextran sulfate s |
| 69 | kNN | 血府逐瘀汤 | lung cancer | 原方 | human_clinical | 2019 | `CNKI:中药药理与临床 2022 | 血府逐瘀汤治疗晚期肺癌瘀血阻络证癌痛` | 是 | 治疗组在此基础上，加用血府逐瘀汤，连续治疗21 d |
| 70 | kNN | 血府逐瘀汤 | hepatitis B | 原方 | human_clinical | 2004 | `PMID:15609594` | 是 | oral intake of XZD and conventional liver protective treatment |
| 71 | kNN | 血府逐瘀汤 | liver cirrhosis | 原方 | human_clinical | 2005 | `CNKI:中国中西医结合杂志 2005 | 血府逐瘀汤对肝硬化门脉血流动力学` | 是 | 血府逐瘀汤对肝硬化门脉血流动力学的影响 |
| 72 | kNN | 补中益气汤 | Alzheimer's disease | 原方 | animal_invivo | 2018 | `PMID:30544702` | 是 | BJIGT administration significantly ameliorated cognitive impairments in Aβ- |
| 73 | kNN | 补中益气汤 | kidney disease | 原方 | animal_invivo | 1996 | `CNKI:河北大学学报(自然科学版) 2015 | 补中益气汤对阿霉素诱导的` | 是 | 分析了补中益气汤对阿霉素肾病的作用和可能的机制 |
| 74 | kNN | 补中益气汤 | osteoarthritis | 原方 | animal_invivo | 2022 | `CNKI:中华中医药杂志 2022 | 补中益气汤对膝骨关节炎大鼠膝关节及I` | 是 | 研究补中益气汤对膝骨关节炎（KOA）大鼠模型的治疗作用 |
| 75 | kNN | 补肾活血汤 | male infertility | 原方 | human_clinical | 2020 | `CNKI:中国男科学杂志 2020 | 补肾活血汤对特发性男性不育症精子质量` | 是 | 治疗组服用中药补肾活血汤治疗,200ml/次,2次/日 |
| 76 | kNN | 补肾活血汤 | chronic kidney disease | 原方 | animal_invivo | 2024 | `PMID:38785272` | 是 | a rat model of renal fibrosis was constructed by 5/6 nephrectomy in vivo |
| 77 | kNN | 通窍活血汤 | lung cancer | 原方 | animal_invivo | 2025 | `CNKI:中国老年学杂志 2025 | 通窍活血汤联合贝伐珠单抗对小鼠肺癌脑` | 是 | 通窍活血汤联合贝伐珠单抗对小鼠肺癌脑转移的疗效及其可能机制 |
| 78 | kNN | 通窍活血汤 | depressive disorder | 原方 | animal_invivo | 2019 | `CNKI:时珍国医国药 2019 | 通窍活血汤对缺血性卒中后抑郁大鼠海马行` | 是 | 通窍活血汤对缺血性卒中后抑郁大鼠行为学及海马齿状回BDNF表达的影响 |
| 79 | kNN | 黄连温胆汤 | colitis | 原方 | animal_invivo | 2026 | `PMID:42406268` | 是 | HLWDD markedly alleviated DSS-induced colitis |
| 80 | kNN | 黄连解毒汤 | gout | 原方 | animal_invivo | 2006 | `CNKI:中国实验方剂学杂志 2023 | 基于NLRP3炎性小体和TLR4` | 是 | 观察黄连解毒汤对急性痛风性关节炎（AGA）模型小鼠炎性损伤的影响 |
| 81 | kNN | 黄连解毒汤 | diarrhea | 原方 | animal_invivo | 2020 | `PMID:32210825` | 是 | 5-fluorouracil (5-Fu) and irinotecan (CPT-11)-induced diarrhea model in mic |
| 82 | kNN | 黄连解毒汤 | kidney disease | 原方 | animal_invivo | 2022 | `PMID:34815154` | 是 | HLJDD exerted protective effects against DN by ameliorating glycolipid meta |
| 83 | kNN | 六味地黄丸 | essential hypertension | 加减/合方 | human_clinical | 2021 | `CNKI:中药材 2021 | 六味地黄丸加减治疗肝肾阴虚型高血压病眩晕的疗` | 是 | 将94例肝肾阴虚型高血压病眩晕患者随机分为对照组与观察组，每组47例 |
| 84 | kNN | 半夏泻心汤 | asthma | 加减/合方 | human_clinical | 2014 | `CNKI:中国中医基础医学杂志 2014 | 半夏泻心汤加减治疗咳嗽变异性哮` | 是 | 将64例咳嗽变异性哮喘患者按随机数字表单盲法分为治疗组和对照组各32例 |
| 85 | kNN | 左归丸 | coronary artery disease | 加减/合方 | human_clinical | 2006 | `CNKI:中成药 2006 | 加味左归丸治疗冠心病心绞痛60例疗效观察` | 是 | 加味左归丸治疗冠心病心绞痛60例疗效观察 |
| 86 | kNN | 生脉散 | stomach cancer | 加减/合方 | human_clinical | 2019 | `CNKI:中国老年学杂志 2019 | 生脉散加味与多西他赛联合曲妥珠单克隆` | 是 | 治疗组在对照组基础上联合生脉散加味治疗 |
| 87 | kNN | 膈下逐瘀汤 | coronary artery disease | 加减/合方 | human_clinical | 2005 | `CNKI:时珍国医国药 2005 | 膈下逐瘀汤治疗冠心病心绞痛38例` | 是 | 治疗组给予膈下逐瘀汤加减 ,水煎服 |
| 88 | kNN | 龙胆泻肝汤 | liver cancer | 加减/合方 | human_clinical | 2014 | `CNKI:中药材 2014 | 龙胆泻肝汤加减联合化疗治疗湿热内阻型原发性肝` | 是 | 龙胆泻肝汤加减联合化疗治疗湿热内阻型原发性肝癌的临床疗效 |
