"""Pure question planner from the frozen retrieval experiment, without model imports."""

import re


def split_query(q):
    """Split independent requests; retain condition clauses and quoted strings."""
    q = q.strip()
    slots = []
    q = q.replace("§", " ")

    def save(m):
        slots.append(m[0])
        return f"§{len(slots) - 1}§"

    masked = re.sub(r'“[^”]*”|"[^"]*"|《[^》]*》', save, q)
    masked = re.sub(
        r"(?:^|[，,。；;：:\s])(?:其[一二三四五]|第[一二三四五1-5](?:个问题|点)?|[1-5一二三四五])[、.．，,：:）)]\s*",
        "；",
        masked,
    )
    ask = r"怎么|如何|哪里|多久|多少|何时|为啥|为什么|哪[个里张些一]|什么|是否|能否|能不能|会不会|吗|怎么办|哪个|谁|为何|可否|几[次天秒]|咋|多长"
    masked = re.sub(r"^(?:我想知道|请问|想了解|请分别说明|帮我查一下)[：:，, ]*", "", masked)
    masked = re.sub(r"(?:另外|还有)?(?:再)?问一下[：:，, ]*", "；", masked)
    chunks = re.split(
        r"[？?；;。\n]+|(?:另外|此外|同时还想问|还想问|以及|并且|还有一个问题|还想知道|另一个问题是|顺便问(?:一下)?)[，,：:]?",
        masked,
    )
    parts = []
    for c in chunks:
        c = c.strip(" ，,：:")
        if not c or re.search(r"(?:请分别说明|以下问题|几个问题|两个问题|分别回答)$", c):
            continue
        buf = ""
        for x in re.split("[，,]", c):
            if (
                buf
                and re.search(ask, buf)
                and re.search(ask, x)
                and not re.match("如果|当|假如", buf)
            ):
                parts.append(buf)
                buf = ""
            buf += ("，" if buf else "") + x
        if buf:
            parts.append(buf)
    parts = [re.sub(r"§(\d+)§", lambda m: slots[int(m[1])], p) for p in parts]
    parts = list(dict.fromkeys(p for p in parts if len(p) >= 3))
    if len(parts) > 5:
        parts = parts[:4] + ["；".join(parts[4:])]
    if len(parts) < 2:
        return [q]
    if len(re.findall(r"XR\d+", q.upper())) == 1 and all(len(x) < 10 for x in parts[1:]):
        return [q]
    for i in range(1, len(parts)):
        if re.match(r"会不会|那它|那这个|结束后|之后|然后|还要|还能|该怎么", parts[i]):
            parts[i] = parts[i - 1][-40:] + "，" + parts[i]
    return parts


def grams(s):
    return [m[0] or m[1] for m in re.finditer(r"[a-z0-9]+|(?=([\u4e00-\u9fff]{2}))", s.lower())]


def alternate_action_query(part: str) -> str | None:
    """Try a nominal form of a short action clause without dropping the time or question."""
    verbs = {"关": "关闭", "开": "打开", "删": "删除", "存": "保存"}
    match = re.fullmatch(
        r"(关闭|打开|删除|保存|安装|上传|下载|提交|导出|导入|启动|重启|退出|切换|关|开|删|存)"
        r"([\u4e00-\u9fff]{2,8}?)(之前|之后|前|后|时)(.{1,50})",
        part,
    )
    if not match:
        return None
    verb, subject, when, rest = match.groups()
    if re.search(r"[不没无未别再的了]", subject):
        return None
    return subject + verbs.get(verb, verb) + when + rest


# Domain vocabulary for candidate retrieval only. It cannot change the question
# given to the generator, satisfy an ID filter, or create a new source.
_SYMPTOMS = (
    (r"提前|滞后|早[了点一]|晚[了点一]|不同步|对不上|慢了|快了|延迟", "偏移 同步"),
    (r"有回音|回声|重音|听到两次", "音轨重叠 回声"),
    (r"没(?:有)?声|无声|没录上|听不到|静音|听不清", "无声 音轨"),
    (r"说话|说的|讲的|讲话|解说|人声|旁白", "讲解 配音 录音"),
    (r"没录全|录不完|不完整|前面|前半|后半|只剩|只有一段|尾巴|少了一段", "片段 缺失 截断"),
    (r"中断|断了|停了|停掉|卡住|卡顿|停止|断开", "停止 中断"),
    (r"录制|录完|录的|拍视频|视频|录了|能录|录到|录像", "录制 录像"),
    (r"旧版|老版|历史|以前", "历史版 版本"),
    (r"发出|上传|传不上|传到|发了|发送", "发送 上传"),
    (r"文件夹|去哪|找不着|找不到|没保存|没了|不在电脑", "保存 下载 文件"),
    (r"拍的图|照片|抓拍|拍照|截图", "静帧 拍摄"),
    (r"网络|断网|离线|重连", "离线 重连"),
)


def symptom_terms(part):
    """Return a small set of distinct search terms for short colloquial questions."""
    if len(part) > 52:
        return []
    context = []
    if re.search(r"音|听|拍手|录音|解说", part):
        context.extend(["音轨", "音频"])
    if re.search(r"秒|分钟", part) and re.search(r"录|断|停|时长|上限|超|满", part):
        context.extend(["录像", "时长", "上限"])
    terms = [
        term
        for pattern, words in _SYMPTOMS
        if re.search(pattern, part)
        for term in words.split()
        if term not in part
    ]
    return list(dict.fromkeys([*terms, *(t for t in context if t not in part)]))[:6]


# Additional vocabulary for ambiguous operations in the recording workbench.
# Each entry is a trigger, an alternate search phrase and independent evidence cues.
# Never substitute an alternate into the user's request or a generated answer.
_OPERATIONS = (
    (
        r"(?:音|声).{0,4}(?:没有|听不见)|没(?:有)?声音|听不到|不出声|无声|没声",
        "回放听不到声音 默认无声 音轨",
        (r"无声|静音", r"回放", r"听不到|没有声音|没录上", r"音轨|音频"),
    ),
    (
        r"解说|旁白|讲解",
        "解说 音轨 旁白",
        (r"解说|旁白|讲解", r"音轨", r"解说|旁白", r"误标|误判|误认为"),
    ),
    (
        r"旧版|历史版|老版|以前|历史模式",
        "历史版 旧版 录像 时长限制",
        (
            r"旧版|历史版|老版",
            r"当前|现行|新版",
            r"限制|上限|截断|自动停止",
            r"自动.{0,2}(?:停止|截断)|单段仅",
            r"录制|录像",
        ),
    ),
    (
        r"放不了|播不全|播放不完整|打不开|无法播放",
        "播放不完整 导入 无法载入 兼容",
        (r"载入|导入|兼容", r"播放|打开|预览", r"无法|不完整|损坏"),
    ),
    (
        r"(?<![不未])关(?:了|闭)?(?:页面|标签页|网页|浏览器)(?!之?前)",
        "关闭页面 浏览器 保存 手动下载",
        (r"关闭页面|关闭标签页", r"浏览器", r"手动下载", r"暂存|保存在"),
    ),
    (r"拍的图|照片|拍照|截图|抓拍", "拍摄 截图 静帧", (r"截图|静帧|照片|拍照", r"拍摄|抓拍")),
    (
        r"哪张|哪一张|发.{0,6}图|图.{0,5}发出",
        "静帧 发送范围 所选 图片",
        (r"所选|已发送|选中|选择", r"范围|计数", r"发送范围|已发送", r"静帧", r"发送"),
    ),
    (
        r"(一直|连续|自动|不停).{0,14}(?:发|传)",
        "云视觉 连续发送 录像 静帧",
        (
            r"连续|持续|一直",
            r"连续(?:发送|上传)|持续(?:发送|上传)",
            r"发送|外发",
            r"所选|勾选|选中",
            r"录像|视频",
        ),
    ),
    (
        r"(?:识别|分析).{0,3}(?:结果|没反应)|没有返回",
        "云视觉 未启用 识别 无返回",
        (r"识别|分析", r"未启用|未主动|主动启用", r"返回|无结果|没有结果"),
    ),
    (
        r"后改|修改|改的|没保住|被覆盖",
        "修改 暂存 同步 旧值覆盖 新值",
        (r"修改|编辑", r"覆盖|丢失", r"暂存|提交", r"同步|冲突"),
    ),
)


def operation_query(part):
    """Bounded query expansion and context clues for short multi-intent requests."""
    if len(part) > 64:
        return "", ()
    phrases, cues = [], []
    for trigger, phrase, patterns in _OPERATIONS:
        if re.search(trigger, part):
            phrases.append(phrase)
            cues.extend(patterns)
    if re.search(r"文件夹|电脑|本机", part) and re.search(r"哪|不在|没有|找不到|没了", part):
        phrases.append("浏览器 保存 手动下载 本机")
        cues.extend((r"浏览器", r"下载", r"保存", r"本机|本地"))
    times = re.findall(r"(?<!\d)(\d{1,4}|一|半)\s*分钟", part)
    for value in times:
        seconds = 30 if value == "半" else 60 if value == "一" else int(value) * 60
        phrases.append(f"{seconds}秒")
        cues.append(rf"(?<!\d){seconds}秒")
    if times and len(phrases) == len(times):
        return "", ()
    if re.search(r"以前|旧版|老版|历史", part) and re.search(r"没了|找不到|不见|消失", part):
        phrases.append("历史版本 覆盖 旧版")
        cues.extend((r"版本|新版", r"覆盖|折叠", r"保留|恢复"))
    if (
        re.search(r"一直|连续|不停", part)
        and re.search(r"录像|视频", part)
        and re.search(r"传|发", part)
    ):
        cues.extend(
            (
                r"(?:连续|持续)(?:上传|发送)(?:视频|录像)",
                r"录像.{0,4}(?:上传|发送)|(?:上传|发送).{0,4}录像",
            )
        )
    if not phrases:
        return "", ()
    return part + " " + " ".join(dict.fromkeys(" ".join(phrases).split())), tuple(
        dict.fromkeys(cues)
    )


def operation_score(text, cues):
    """Count distinct matches, with a small preference for the subject of the passage."""
    title = text[:36].split("。", 1)[0]
    return sum(1 + 0.4 * bool(re.search(cue, title)) for cue in cues if re.search(cue, text))


def detail_score(part, text):
    """Prefer explicit constraints over generic examples that share only a topic."""
    bonus = 0
    for trigger, evidence in (
        (r"传不上|上传失败", r"上传"),
        (r"放不了|播不全|播放不完整", r"无法载入|无法播放|不完整|兼容"),
        (r"(?<![不未])关(?:了|闭)?页面(?!之?前)", r"关闭页面"),
        (r"解说|旁白|讲解", r"解说|旁白|讲解"),
        (r"解说", r"解说"),
        (r"一直|连续|不停", r"连续发送|连续上传|持续发送|持续上传"),
        (r"哪张|哪一张", r"发送范围|已发送"),
        (r"只剩|却只有|只留", r"只(?:保留|有|剩)|仅保留"),
        (r"声音.{0,3}没有|听不到", r"听不到|没有声音"),
        (r"麦克风.{0,4}坏", r"麦克风.{0,3}(?:失灵|故障|坏)"),
        (r"缓存", r"浏览器缓存"),
    ):
        if re.search(trigger, part) and re.search(evidence, text):
            bonus += 2.5
    if (
        re.search(r"录像|视频", part)
        and re.search(r"一直|连续|不停", part)
        and re.search(r"传|发", part)
        and re.search(r"(?:连续|持续)(?:上传|发送)(?:视频|录像)", text)
    ):
        bonus += 2.5
    return min(5, bonus)
