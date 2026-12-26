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
