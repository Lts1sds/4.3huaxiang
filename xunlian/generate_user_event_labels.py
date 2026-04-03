from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any


SESSION_GAP = timedelta(minutes=30)

LABEL_BUSINESS_REASONS = {
    "用户活跃等级": "决定触达频率、触达时机和运营资源优先级。",
    "盘中关注度": "决定内容和推送的最佳触达时段。",
    "市场关注强度": "区分用户更适合简报型内容还是实时异动型内容。",
    "交易周期偏好": "决定更适合推热点异动工具，还是推深度研究与基本面内容。",
    "交易反应速度": "帮助判断用户是否适合强刺激型触达和更及时的交易辅助。",
    "仓位风格": "影响风险提示强度、工具推荐类型和运营语气。",
    "换手风格": "决定更适合推机会发现类内容还是组合跟踪类内容。",
    "盈亏处置风格": "用于策略教育、风险控制和止盈止损工具推荐。",
    "决策依据偏好": "决定首页内容流结构、推荐位排序和 Push 话术。",
    "热点参与倾向": "决定是否优先推热点榜、涨停复盘和事件驱动内容。",
    "推荐触发敏感度": "决定资源位更该给工具入口还是直接机会卡片。",
    "风险行为倾向": "决定运营语气、内容风险级别和转化策略。",
    "内容深度偏好": "决定推快讯摘要还是长文解读。",
    "内容主题偏好": "决定资讯内容在个股、板块、复盘等主题上的分配。",
    "内容形式偏好": "决定优先推图文、视频、直播还是音频类素材。",
    "信息时效偏好": "决定更适合实时推送、日内汇总还是盘后复盘。",
}

MODULE_KEYWORDS = {
    "trade": ["交易", "持仓", "撤单", "资产", "jiaoyi", "chicang", "chedan"],
    "fundamental": ["F10", "简况", "财报", "研报", "业绩", "年报", "季报"],
    "news": ["新闻", "资讯", "快讯", "push", "msg", "news", "消息", "公告"],
    "community": ["论股", "评论", "投票", "sns", "社区"],
    "home": ["首页", "发现流", "卡片区", "宫格", "shouye", "faxian", "jrtt", "推荐"],
    "search": ["搜索", "问财", "search", "wencai"],
    "watchlist": ["自选", "复盘", "zixuan", "fsyl"],
    "intraday": ["分时", "日k", "k线", "newfenshi", "hxkline", "行情", "五档", "指标"],
    "ai": ["AI", "ai助手", "aifusion", "工具箱", "智能"],
}

DECISION_KEYWORDS = {
    "technical": ["分时", "日k", "k线", "五档", "指标", "光标", "副图", "筹码", "成交量", "均线", "买入线", "异动"],
    "fundamental": ["F10", "简况", "财报", "研报", "业绩", "估值", "公司概况"],
    "news": ["新闻", "资讯", "公告", "push", "消息", "快讯"],
    "hotspot": ["热点", "热门", "题材", "概念", "发现流", "论股", "投票", "今日头条", "弹幕"],
}

THEME_KEYWORDS = {
    "个股": ["涉及的股票是:", "个股", "分时", "日k", "自选", "简况", "F10"],
    "板块": ["板块", "题材", "概念", "行业", "热点", "热门", "成分股"],
    "宏观": ["大盘", "沪深", "指数", "市场", "宏观"],
    "策略": ["指标", "分析", "策略", "选股", "AI助手", "工具箱"],
    "财报": ["财报", "年报", "季报", "业绩", "研报"],
    "公告": ["公告", "notice"],
    "复盘": ["复盘", "fsyl", "盘后"],
}

FORMAT_KEYWORDS = {
    "视频型": ["视频", "video"],
    "直播型": ["直播", "live"],
    "音频摘要型": ["音频", "audio"],
}

STOCK_PATTERN = re.compile(r"涉及的股票是:([0-9A-Z]{5,7})")


@dataclass(frozen=True)
class Event:
    raw_desc: str
    normalized_desc: str
    timestamp: datetime
    code: str
    flag: int

    @property
    def text(self) -> str:
        return " ".join([self.raw_desc, self.normalized_desc, self.code])


@dataclass
class LabelResult:
    label_value: str
    business_reason: str
    assignment_reason: str
    data_status: str
    confidence: float
    evidence: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "label_value": self.label_value,
            "business_reason": self.business_reason,
            "assignment_reason": self.assignment_reason,
            "data_status": self.data_status,
            "confidence": round(self.confidence, 3),
            "evidence": self.evidence,
        }


@dataclass
class UserFeatures:
    user_id: str
    total_events: int
    active_days: int
    total_window_days: int
    sessions: int
    avg_session_minutes: float
    events_per_active_day: float
    sessions_per_active_day: float
    trading_hours_ratio: float
    after_close_ratio: float
    night_ratio: float
    morning_ratio: float
    afternoon_ratio: float
    module_counts: Counter[str]
    decision_counts: Counter[str]
    theme_counts: Counter[str]
    format_counts: Counter[str]
    action_counts: Counter[str]
    top_stocks: list[tuple[str, int]]
    stock_mentions: int
    growth_board_ratio: float
    etf_ratio: float
    recommend_surface_count: int
    self_research_count: int
    recommendation_ratio: float
    signal_count: int
    trade_followup_count: int
    trade_followup_rate: float
    median_signal_to_trade_min: float | None
    recommend_to_trade_rate: float
    review_event_count: int
    push_count: int
    content_total: int
    market_attention_per_day: float
    hotspot_ratio: float
    content_depth_score: float
    trade_signal_counts: Counter[str]
    distinct_stock_count: int
    distinct_trade_stock_count: int
    top_stock_concentration: float
    top_modules: list[tuple[str, int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate user labels from buried-point event logs."
    )
    parser.add_argument(
        "--input-dir",
        default="/mnt/workspace/埋点-3.25-3.31",
        help="Directory containing user event JSON text files.",
    )
    parser.add_argument(
        "--output-json",
        default="/mnt/workspace/xunlian/user_event_labels_2026-03-25_03-31.json",
        help="Destination JSON file for structured label results.",
    )
    parser.add_argument(
        "--output-csv",
        default="/mnt/workspace/xunlian/user_event_labels_2026-03-25_03-31.csv",
        help="Destination CSV file for flattened label results.",
    )
    return parser.parse_args()


def has_any(text: str, keywords: list[str]) -> bool:
    text_lower = text.lower()
    return any(keyword.lower() in text_lower for keyword in keywords)


def has_trade_context(text: str) -> bool:
    text_lower = text.lower()
    return any(marker in text for marker in ["交易", "下单", "持仓", "资产", "委托", "撤单"]) or any(
        marker in text_lower
        for marker in ["jiaoyi", "xiadan", "mairu", "maichu", "chicang", "zichan", "chedan"]
    )


def detect_trade_signals(text: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    text_lower = text.lower()
    trade_context = has_trade_context(text)

    if trade_context and ("买入" in text or "mairu" in text_lower):
        counter["buy"] += 1
    if trade_context and ("卖出" in text or "maichu" in text_lower):
        counter["sell"] += 1
    if "持仓" in text or "chicang" in text_lower:
        counter["position"] += 1
    if "资产" in text or "zichan" in text_lower:
        counter["asset"] += 1
    if trade_context and has_any(text, ["撤单", "委托", "订单", "成单"]):
        counter["order"] += 1
    if (
        trade_context and has_any(text, ["成本", "盈亏", "跌破成本", "止盈", "止损"])
    ) or ("月收益" in text and ("资产" in text or "thszcfx" in text_lower)):
        counter["pnl_focus"] += 1
    if trade_context and ("跌破成本" in text or "亏损" in text):
        counter["loss_averaging"] += 1
    if trade_context and "刷新" in text:
        counter["refresh"] += 1
    if trade_context and ("升序" in text or "降序" in text):
        counter["sort"] += 1
    return counter


def primary_module(text: str) -> str:
    ordered_modules = [
        "trade",
        "fundamental",
        "community",
        "news",
        "home",
        "search",
        "watchlist",
        "intraday",
        "ai",
    ]
    for module_name in ordered_modules:
        if has_any(text, MODULE_KEYWORDS[module_name]):
            return module_name
    return "other"


def extract_stock_id(text: str) -> str | None:
    match = STOCK_PATTERN.search(text)
    if not match:
        return None
    return match.group(1)


def detect_actions(text: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    if has_any(text, ["展示", "曝光", "show", "load", "列表"]):
        counter["show_like"] += 1
    if has_any(text, ["停留", "playtime", "over", "时长", "leave"]):
        counter["stay_like"] += 1
    if has_any(text, ["点击", "打开", "play", "click", "open", "分享"]):
        counter["click_like"] += 1
    if has_any(
        text,
        ["搜索", "详情", "longinform", "F10", "简况", "回复", "分析", "指标", "评论"],
    ):
        counter["deep_like"] += 1
    if has_any(text, ["复盘", "fsyl", "盘后"]):
        counter["review_like"] += 1
    return counter


def transition_role(text: str) -> str:
    if has_any(text, MODULE_KEYWORDS["trade"]):
        return "trade"
    if has_any(
        text,
        ["首页", "发现流", "卡片区", "宫格", "push", "推荐", "今日头条", "热门", "热点"],
    ):
        return "recommend"
    if has_any(text, ["新闻", "资讯", "公告", "消息", "news", "push", "快讯"]):
        return "news"
    if has_any(text, ["论股", "评论", "投票", "题材", "概念", "sns", "社区"]):
        return "hotspot"
    if has_any(
        text,
        ["搜索", "问财", "自选", "分时", "日k", "k线", "F10", "简况", "行情"],
    ):
        return "research"
    return "other"


def load_events(path: Path) -> list[Event]:
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    seen: set[tuple[Any, ...]] = set()
    events: list[Event] = []
    for group in raw:
        for item in group:
            item_tuple = tuple(item)
            if item_tuple in seen:
                continue
            seen.add(item_tuple)
            events.append(
                Event(
                    raw_desc=str(item[0]),
                    normalized_desc=str(item[1]),
                    timestamp=datetime.strptime(str(item[2]), "%Y-%m-%d %H:%M:%S"),
                    code=str(item[3]),
                    flag=int(item[4]),
                )
            )
    events.sort(key=lambda event: event.timestamp)
    return events


def build_sessions(timestamps: list[datetime]) -> list[tuple[datetime, datetime, int]]:
    if not timestamps:
        return []

    sessions: list[tuple[datetime, datetime, int]] = []
    session_start = timestamps[0]
    previous = timestamps[0]
    count = 1

    for current in timestamps[1:]:
        if current - previous > SESSION_GAP:
            sessions.append((session_start, previous, count))
            session_start = current
            count = 1
        else:
            count += 1
        previous = current

    sessions.append((session_start, previous, count))
    return sessions


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def minmax_map(values: list[float]) -> dict[float, float]:
    unique_values = sorted(set(values))
    if not unique_values:
        return {}
    min_value = unique_values[0]
    max_value = unique_values[-1]
    if math.isclose(min_value, max_value):
        return {value: 0.5 for value in unique_values}
    return {value: (value - min_value) / (max_value - min_value) for value in unique_values}


def compute_features(user_id: str, events: list[Event], total_window_days: int) -> UserFeatures:
    timestamps = [event.timestamp for event in events]
    sessions = build_sessions(timestamps)
    session_minutes = [
        (end - start).total_seconds() / 60.0 for start, end, _ in sessions
    ]
    active_days = len({event.timestamp.date().isoformat() for event in events})

    module_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    theme_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    stock_counts: Counter[str] = Counter()
    trade_signal_counts: Counter[str] = Counter()
    trade_stock_counts: Counter[str] = Counter()

    trading_hours = 0
    after_close = 0
    night = 0
    morning = 0
    afternoon = 0
    growth_board_mentions = 0
    etf_mentions = 0
    recommend_surface_count = 0
    self_research_count = 0
    review_event_count = 0
    push_count = 0

    transition_events: list[tuple[datetime, str]] = []

    for event in events:
        combined_text = event.text
        module_counts[primary_module(combined_text)] += 1

        for decision_name, keywords in DECISION_KEYWORDS.items():
            if has_any(combined_text, keywords):
                decision_counts[decision_name] += 1

        for theme_name, keywords in THEME_KEYWORDS.items():
            if has_any(combined_text, keywords):
                theme_counts[theme_name] += 1

        format_detected = False
        for format_name, keywords in FORMAT_KEYWORDS.items():
            if has_any(combined_text, keywords):
                format_counts[format_name] += 1
                format_detected = True
        if not format_detected and has_any(
            combined_text, ["新闻", "资讯", "F10", "简况", "评论", "论股", "文本"]
        ):
            format_counts["图文型"] += 1

        action_counts.update(detect_actions(combined_text))
        trade_signals = detect_trade_signals(combined_text)
        trade_signal_counts.update(trade_signals)

        stock_id = extract_stock_id(combined_text)
        if stock_id:
            stock_counts[stock_id] += 1
            if trade_signals:
                trade_stock_counts[stock_id] += 1
            if stock_id.startswith(("300", "301", "688", "920", "830", "831", "832", "833", "834", "835", "836", "837", "838", "839")):
                growth_board_mentions += 1
            if stock_id.startswith(("159", "510", "511", "512", "513", "515", "516", "517", "518", "560", "561", "562", "563", "588")):
                etf_mentions += 1

        if has_any(
            combined_text,
            ["首页", "发现流", "宫格", "卡片区", "推荐", "push", "今日头条", "热门", "热点"],
        ):
            recommend_surface_count += 1
        if has_any(
            combined_text,
            ["搜索", "问财", "自选", "分时", "日k", "k线", "F10", "简况", "行情", "资讯"],
        ):
            self_research_count += 1
        if has_any(combined_text, ["复盘", "fsyl", "盘后"]):
            review_event_count += 1
        if has_any(combined_text, ["push"]):
            push_count += 1

        hour = event.timestamp.hour
        if 9 <= hour < 12:
            morning += 1
        if 13 <= hour < 15:
            afternoon += 1
        if (9 <= hour < 12) or (13 <= hour < 15):
            trading_hours += 1
        if 15 <= hour < 24:
            after_close += 1
        if hour >= 20 or hour < 6:
            night += 1

        transition_events.append((event.timestamp, transition_role(combined_text)))

    signal_lags: list[float] = []
    recommend_trade_lags: list[float] = []
    signal_events = 0
    recommend_events = 0
    for index, (timestamp, role) in enumerate(transition_events):
        if role in {"recommend", "news", "hotspot"}:
            signal_events += 1
        if role == "recommend":
            recommend_events += 1

        if role not in {"recommend", "news", "hotspot"}:
            continue
        for next_index in range(index + 1, min(index + 30, len(transition_events))):
            next_timestamp, next_role = transition_events[next_index]
            lag_minutes = (next_timestamp - timestamp).total_seconds() / 60.0
            if lag_minutes < 0:
                continue
            if lag_minutes > 60:
                break
            if next_role == "trade":
                signal_lags.append(lag_minutes)
                if role == "recommend":
                    recommend_trade_lags.append(lag_minutes)
                break

    total_events = len(events)
    content_total = sum(decision_counts.values())
    top_stocks = stock_counts.most_common(5)
    market_attention_per_day = safe_ratio(
        module_counts["intraday"] + 0.8 * module_counts["watchlist"] + 0.4 * module_counts["news"],
        max(active_days, 1),
    )
    content_depth_score = safe_ratio(
        action_counts["deep_like"] + 1.2 * action_counts["stay_like"] + 1.5 * module_counts["fundamental"] + action_counts["review_like"],
        action_counts["show_like"] + action_counts["click_like"] + action_counts["deep_like"] + action_counts["stay_like"],
    )

    return UserFeatures(
        user_id=user_id,
        total_events=total_events,
        active_days=active_days,
        total_window_days=total_window_days,
        sessions=len(sessions),
        avg_session_minutes=sum(session_minutes) / len(session_minutes) if session_minutes else 0.0,
        events_per_active_day=safe_ratio(total_events, active_days),
        sessions_per_active_day=safe_ratio(len(sessions), active_days),
        trading_hours_ratio=safe_ratio(trading_hours, total_events),
        after_close_ratio=safe_ratio(after_close, total_events),
        night_ratio=safe_ratio(night, total_events),
        morning_ratio=safe_ratio(morning, total_events),
        afternoon_ratio=safe_ratio(afternoon, total_events),
        module_counts=module_counts,
        decision_counts=decision_counts,
        theme_counts=theme_counts,
        format_counts=format_counts,
        action_counts=action_counts,
        top_stocks=top_stocks,
        stock_mentions=sum(stock_counts.values()),
        growth_board_ratio=safe_ratio(growth_board_mentions, max(sum(stock_counts.values()), 1)),
        etf_ratio=safe_ratio(etf_mentions, max(sum(stock_counts.values()), 1)),
        recommend_surface_count=recommend_surface_count,
        self_research_count=self_research_count,
        recommendation_ratio=safe_ratio(
            recommend_surface_count,
            recommend_surface_count + self_research_count,
        ),
        signal_count=signal_events,
        trade_followup_count=len(signal_lags),
        trade_followup_rate=safe_ratio(len(signal_lags), signal_events),
        median_signal_to_trade_min=median(signal_lags) if signal_lags else None,
        recommend_to_trade_rate=safe_ratio(len(recommend_trade_lags), max(recommend_events, 1)),
        review_event_count=review_event_count,
        push_count=push_count,
        content_total=content_total,
        market_attention_per_day=market_attention_per_day,
        hotspot_ratio=safe_ratio(
            decision_counts["hotspot"],
            max(content_total, 1),
        ),
        content_depth_score=content_depth_score,
        trade_signal_counts=trade_signal_counts,
        distinct_stock_count=len(stock_counts),
        distinct_trade_stock_count=len(trade_stock_counts),
        top_stock_concentration=safe_ratio(top_stocks[0][1], max(sum(stock_counts.values()), 1)) if top_stocks else 0.0,
        top_modules=module_counts.most_common(5),
    )


def confidence_from_score(score: float, floor: float = 0.55, ceiling: float = 0.92) -> float:
    return max(floor, min(ceiling, score))


def insufficient_label(label_name: str, reason: str, evidence: dict[str, Any]) -> LabelResult:
    return LabelResult(
        label_value="数据不足以判断",
        business_reason=LABEL_BUSINESS_REASONS[label_name],
        assignment_reason=reason,
        data_status="insufficient",
        confidence=0.2,
        evidence=evidence,
    )


def direct_order_count(features: UserFeatures) -> int:
    return (
        features.trade_signal_counts["buy"]
        + features.trade_signal_counts["sell"]
        + features.trade_signal_counts["order"]
    )


def trade_module_ratio(features: UserFeatures) -> float:
    return safe_ratio(features.module_counts["trade"], max(features.total_events, 1))


def technical_share(features: UserFeatures) -> float:
    return safe_ratio(features.decision_counts["technical"], max(features.content_total, 1))


def classify_active_level(features: UserFeatures, cohort_norms: dict[str, dict[float, float]]) -> LabelResult:
    score = (
        0.30 * cohort_norms["active_days_ratio"][safe_ratio(features.active_days, features.total_window_days)]
        + 0.30 * cohort_norms["events_per_active_day"][features.events_per_active_day]
        + 0.20 * cohort_norms["sessions_per_active_day"][features.sessions_per_active_day]
        + 0.20 * cohort_norms["avg_session_minutes"][features.avg_session_minutes]
    )
    if features.active_days <= 1 and features.total_events < 80:
        value = "沉默用户"
    elif score < 0.30:
        value = "低活跃"
    elif score < 0.55:
        value = "中活跃"
    elif score < 0.78:
        value = "高活跃"
    else:
        value = "超高活跃"
    reason = (
        f"近{features.total_window_days}天活跃{features.active_days}天，"
        f"日均去重事件{features.events_per_active_day:.1f}次，"
        f"日均会话{features.sessions_per_active_day:.1f}次，"
        f"平均会话时长{features.avg_session_minutes:.1f}分钟。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["用户活跃等级"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(0.60 + score * 0.30),
        evidence={
            "active_days": features.active_days,
            "window_days": features.total_window_days,
            "events_per_active_day": round(features.events_per_active_day, 2),
            "sessions_per_active_day": round(features.sessions_per_active_day, 2),
            "avg_session_minutes": round(features.avg_session_minutes, 2),
        },
    )


def classify_intraday_attention(features: UserFeatures) -> LabelResult:
    if features.night_ratio >= 0.22 and features.trading_hours_ratio < 0.55:
        value = "非交易时段活跃"
    elif features.after_close_ratio >= 0.30:
        value = "盘后活跃"
    elif features.trading_hours_ratio >= 0.60 and features.after_close_ratio >= 0.18:
        value = "全天候活跃"
    else:
        value = "盘中高活跃"
    reason = (
        f"交易时段事件占比{features.trading_hours_ratio:.1%}，"
        f"15点后占比{features.after_close_ratio:.1%}，"
        f"夜间占比{features.night_ratio:.1%}。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["盘中关注度"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(
            0.60 + max(features.trading_hours_ratio, features.after_close_ratio, features.night_ratio) * 0.25
        ),
        evidence={
            "trading_hours_ratio": round(features.trading_hours_ratio, 4),
            "after_close_ratio": round(features.after_close_ratio, 4),
            "night_ratio": round(features.night_ratio, 4),
        },
    )


def classify_market_attention(features: UserFeatures, cohort_norms: dict[str, dict[float, float]]) -> LabelResult:
    score = cohort_norms["market_attention_per_day"][features.market_attention_per_day]
    if score < 0.25:
        value = "轻度看盘"
    elif score < 0.72:
        value = "中度看盘"
    else:
        value = "重度盯盘"
    reason = (
        f"分时/K线相关事件{features.module_counts['intraday']}次，"
        f"自选/复盘事件{features.module_counts['watchlist']}次，"
        f"折算后日均市场关注强度{features.market_attention_per_day:.1f}。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["市场关注强度"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(0.60 + score * 0.28),
        evidence={
            "intraday_count": features.module_counts["intraday"],
            "watchlist_count": features.module_counts["watchlist"],
            "news_count": features.module_counts["news"],
            "market_attention_per_day": round(features.market_attention_per_day, 2),
        },
    )


def classify_trade_cycle(features: UserFeatures) -> LabelResult:
    direct_orders = direct_order_count(features)
    trade_presence = direct_orders + features.trade_signal_counts["position"] + features.trade_signal_counts["asset"]
    intraday_share = safe_ratio(features.module_counts["intraday"], max(features.total_events, 1))
    trade_ratio = trade_module_ratio(features)
    tech_share = technical_share(features)

    if trade_presence < 20 and features.module_counts["trade"] < 40:
        return insufficient_label(
            "交易周期偏好",
            "交易相关弱信号仍然偏少，暂时只能看到少量交易页访问，难以稳定区分短线、波段和中长期。",
            {
                "direct_order_count": direct_orders,
                "position_count": features.trade_signal_counts["position"],
                "asset_count": features.trade_signal_counts["asset"],
                "trade_module_count": features.module_counts["trade"],
            },
        )

    short_signal = (
        direct_orders >= 20
        and tech_share >= 0.40
        and (
            (intraday_share >= 0.25 and features.trading_hours_ratio >= 0.72)
            or trade_ratio >= 0.20
        )
    )
    long_signal = (
        direct_orders <= 12
        and (
            features.after_close_ratio >= 0.20
            or features.module_counts["fundamental"] >= 120
            or features.content_depth_score >= 0.36
        )
    )

    if short_signal:
        value = "短线"
    elif long_signal:
        value = "中长期"
    else:
        value = "波段"

    reason = (
        f"基于显式买卖/委托弱信号{direct_orders}次、持仓/资产相关{trade_presence - direct_orders}次，"
        f"分时事件占比{intraday_share:.1%}，盘后占比{features.after_close_ratio:.1%}做代理判断，更偏{value}。"
    )
    confidence = confidence_from_score(
        0.50
        + min(0.16, safe_ratio(trade_presence, 120) * 0.16)
        + min(0.12, max(intraday_share, trade_ratio, features.after_close_ratio) * 0.18),
        floor=0.50,
        ceiling=0.78,
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["交易周期偏好"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence,
        evidence={
            "direct_order_count": direct_orders,
            "position_count": features.trade_signal_counts["position"],
            "asset_count": features.trade_signal_counts["asset"],
            "intraday_share": round(intraday_share, 4),
            "after_close_ratio": round(features.after_close_ratio, 4),
            "trade_module_ratio": round(trade_ratio, 4),
            "technical_share": round(tech_share, 4),
        },
    )


def classify_position_style(features: UserFeatures) -> LabelResult:
    buy_count = features.trade_signal_counts["buy"]
    sell_count = features.trade_signal_counts["sell"]
    position_count = features.trade_signal_counts["position"]
    asset_count = features.trade_signal_counts["asset"]
    pnl_focus = features.trade_signal_counts["pnl_focus"]
    position_presence = position_count + asset_count + pnl_focus
    trade_ratio = trade_module_ratio(features)

    if position_presence < 12 and features.module_counts["trade"] < 40:
        return insufficient_label(
            "仓位风格",
            "持仓、资产和交易页弱信号都偏少，暂时不足以做仓位参与强弱的代理判断。",
            {
                "position_count": position_count,
                "asset_count": asset_count,
                "pnl_focus_count": pnl_focus,
                "trade_module_count": features.module_counts["trade"],
            },
        )

    if trade_ratio >= 0.12 and (position_count >= 150 or asset_count >= 120 or pnl_focus >= 20):
        value = "重仓参与"
    elif trade_ratio < 0.06 and position_count <= 30 and asset_count <= 80 and buy_count + sell_count <= 20:
        value = "轻仓试探"
    else:
        value = "均衡参与"

    reason = (
        f"基于持仓相关{position_count}次、资产相关{asset_count}次、盈亏/成本关注{pnl_focus}次和交易页事件占比{trade_ratio:.1%}做弱代理推断，更接近{value}，不代表真实资金使用率。"
    )
    confidence = confidence_from_score(
        0.48 + min(0.18, safe_ratio(position_presence, 220) * 0.18) + min(0.08, trade_ratio * 0.2),
        floor=0.48,
        ceiling=0.74,
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["仓位风格"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence,
        evidence={
            "position_count": position_count,
            "asset_count": asset_count,
            "pnl_focus_count": pnl_focus,
            "buy_count": buy_count,
            "sell_count": sell_count,
            "trade_module_ratio": round(trade_ratio, 4),
        },
    )


def classify_turnover_style(features: UserFeatures) -> LabelResult:
    direct_orders = direct_order_count(features)
    buy_count = features.trade_signal_counts["buy"]
    sell_count = features.trade_signal_counts["sell"]
    trade_ratio = trade_module_ratio(features)

    if direct_orders >= 120 or (buy_count + sell_count >= 80 and features.distinct_stock_count >= 30) or trade_ratio >= 0.18:
        value = "高换手"
    elif (
        direct_orders <= 12
        and buy_count + sell_count <= 8
        and (features.trade_signal_counts["position"] + features.trade_signal_counts["asset"] >= 20 or features.after_close_ratio >= 0.18)
    ):
        value = "低换手"
    else:
        value = "中换手"

    reason = (
        f"基于买卖/委托弱信号{direct_orders}次、涉及股票{features.distinct_stock_count}只、Top1股票关注集中度{features.top_stock_concentration:.1%}做弱代理推断，换手更接近{value}。"
    )
    confidence = confidence_from_score(
        0.50
        + min(0.14, safe_ratio(direct_orders, 180) * 0.14)
        + min(0.10, safe_ratio(features.distinct_stock_count, 120) * 0.10),
        floor=0.50,
        ceiling=0.76,
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["换手风格"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence,
        evidence={
            "direct_order_count": direct_orders,
            "buy_count": buy_count,
            "sell_count": sell_count,
            "distinct_stock_count": features.distinct_stock_count,
            "distinct_trade_stock_count": features.distinct_trade_stock_count,
            "top_stock_concentration": round(features.top_stock_concentration, 4),
        },
    )


def classify_pnl_disposition(features: UserFeatures) -> LabelResult:
    buy_count = features.trade_signal_counts["buy"]
    sell_count = features.trade_signal_counts["sell"]
    position_count = features.trade_signal_counts["position"]
    pnl_focus = features.trade_signal_counts["pnl_focus"]
    loss_averaging = features.trade_signal_counts["loss_averaging"]

    if loss_averaging >= 1 or (pnl_focus >= 25 and buy_count >= max(12, sell_count * 1.35)):
        value = "抗亏补仓"
        if loss_averaging >= 1:
            reason = (
                f"出现{loss_averaging}次“跌破成本/亏损”相关信号，且买入弱信号{buy_count}次高于卖出{sell_count}次，弱代理更接近{value}。"
            )
        else:
            reason = (
                f"盈亏/成本关注{pnl_focus}次，且买入弱信号{buy_count}次明显高于卖出{sell_count}次，弱代理更接近{value}。"
            )
    elif pnl_focus >= 6 and sell_count >= max(8, buy_count * 0.55):
        value = "止盈止损"
        reason = (
            f"盈亏/成本关注{pnl_focus}次，卖出弱信号{sell_count}次，买卖两侧都有明显动作，弱代理更接近{value}。"
        )
    elif pnl_focus >= 3 and position_count >= 20 and buy_count + sell_count < 25:
        value = "持仓观察"
        reason = (
            f"盈亏/成本关注{pnl_focus}次，持仓查看{position_count}次，但买卖动作仅{buy_count + sell_count}次，更多表现为{value}。"
        )
    else:
        return insufficient_label(
            "盈亏处置风格",
            "当前仍缺少足够的盈亏结果和卖出后反馈链路，只能看到零散的交易弱信号，无法稳定区分止盈止损、抗亏补仓或持仓观察。",
            {
                "buy_count": buy_count,
                "sell_count": sell_count,
                "position_count": position_count,
                "pnl_focus_count": pnl_focus,
                "loss_averaging_count": loss_averaging,
            },
        )

    confidence = confidence_from_score(
        0.46 + min(0.20, safe_ratio(pnl_focus + loss_averaging * 6, 60) * 0.20),
        floor=0.46,
        ceiling=0.72,
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["盈亏处置风格"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence,
        evidence={
            "buy_count": buy_count,
            "sell_count": sell_count,
            "position_count": position_count,
            "pnl_focus_count": pnl_focus,
            "loss_averaging_count": loss_averaging,
        },
    )


def classify_reaction_speed(features: UserFeatures, cohort_norms: dict[str, dict[float, float]]) -> LabelResult:
    if features.signal_count < 80 or features.median_signal_to_trade_min is None:
        return insufficient_label(
            "交易反应速度",
            "当前埋点里缺少真实下单和委托链路，只能观察内容信号到交易页的弱代理，但当前有效链路数量不足。",
            {
                "signal_count": features.signal_count,
                "trade_followup_count": features.trade_followup_count,
            },
        )

    lag_norm = 1.0 - cohort_norms["median_signal_to_trade_min"][features.median_signal_to_trade_min]
    score = 0.70 * cohort_norms["trade_followup_rate"][features.trade_followup_rate] + 0.30 * lag_norm
    if score < 0.34:
        value = "审慎型"
    elif score < 0.67:
        value = "快决策型"
    else:
        value = "冲动决策型"
    reason = (
        f"在{features.signal_count}次推荐/资讯/热点信号中，有{features.trade_followup_count}次在1小时内进入交易相关页，"
        f"跟进率{features.trade_followup_rate:.1%}，中位滞后{features.median_signal_to_trade_min:.2f}分钟。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["交易反应速度"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence_from_score(0.52 + score * 0.25, floor=0.52, ceiling=0.82),
        evidence={
            "signal_count": features.signal_count,
            "trade_followup_count": features.trade_followup_count,
            "trade_followup_rate": round(features.trade_followup_rate, 4),
            "median_signal_to_trade_min": round(features.median_signal_to_trade_min, 3),
        },
    )


def classify_decision_preference(features: UserFeatures) -> LabelResult:
    if features.content_total < 120:
        return insufficient_label(
            "决策依据偏好",
            "可用于判断技术面、基本面、资讯、热点的内容事件太少，无法稳定区分决策依据。",
            {
                "content_total": features.content_total,
                "decision_counts": dict(features.decision_counts),
            },
        )

    ordered = features.decision_counts.most_common()
    top_name, top_count = ordered[0]
    second_count = ordered[1][1] if len(ordered) > 1 else 0
    top_share = safe_ratio(top_count, features.content_total)
    close_competition = second_count > 0 and safe_ratio(top_count, second_count) < 1.2
    if top_share < 0.45 or close_competition:
        value = "混合型"
    else:
        mapping = {
            "technical": "技术面驱动",
            "fundamental": "基本面驱动",
            "news": "资讯事件驱动",
            "hotspot": "热点题材驱动",
        }
        value = mapping[top_name]
    reason = (
        f"技术面相关{features.decision_counts['technical']}次，"
        f"资讯事件{features.decision_counts['news']}次，"
        f"热点题材{features.decision_counts['hotspot']}次，"
        f"基本面{features.decision_counts['fundamental']}次。"
    )
    confidence = 0.58 + min(0.26, abs(top_share - safe_ratio(second_count, features.content_total)) * 0.5)
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["决策依据偏好"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(confidence),
        evidence={
            "decision_counts": dict(features.decision_counts),
            "content_total": features.content_total,
            "top_share": round(top_share, 4),
        },
    )


def classify_hotspot_tendency(features: UserFeatures, cohort_norms: dict[str, dict[float, float]]) -> LabelResult:
    score = cohort_norms["hotspot_ratio"][features.hotspot_ratio]
    if score < 0.34:
        value = "低"
    elif score < 0.67:
        value = "中"
    else:
        value = "高"
    reason = (
        f"热点/题材/社区相关内容占内容消费的{features.hotspot_ratio:.1%}，"
        f"社区模块事件{features.module_counts['community']}次，"
        f"首页推荐模块事件{features.module_counts['home']}次。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["热点参与倾向"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(0.58 + score * 0.26),
        evidence={
            "hotspot_ratio": round(features.hotspot_ratio, 4),
            "community_count": features.module_counts["community"],
            "home_count": features.module_counts["home"],
        },
    )


def classify_recommendation_sensitivity(features: UserFeatures) -> LabelResult:
    ratio = features.recommendation_ratio
    if ratio < 0.14 and features.recommend_to_trade_rate < 0.08:
        value = "自主研究型"
    elif ratio < 0.26:
        value = "推荐辅助型"
    else:
        value = "推荐驱动型"
    reason = (
        f"推荐入口事件{features.recommend_surface_count}次，"
        f"自主研究入口事件{features.self_research_count}次，"
        f"推荐入口占比{ratio:.1%}，推荐后进入交易相关页的跟进率{features.recommend_to_trade_rate:.1%}。"
    )
    confidence = 0.58 + min(0.22, abs(ratio - 0.20))
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["推荐触发敏感度"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence_from_score(confidence, floor=0.54, ceiling=0.82),
        evidence={
            "recommend_surface_count": features.recommend_surface_count,
            "self_research_count": features.self_research_count,
            "recommendation_ratio": round(ratio, 4),
            "recommend_to_trade_rate": round(features.recommend_to_trade_rate, 4),
        },
    )


def classify_risk_tendency(features: UserFeatures, cohort_norms: dict[str, dict[float, float]]) -> LabelResult:
    intraday_share = safe_ratio(features.module_counts["intraday"], max(features.total_events, 1))
    score = (
        0.35 * cohort_norms["intraday_share"][intraday_share]
        + 0.25 * cohort_norms["hotspot_ratio"][features.hotspot_ratio]
        + 0.20 * cohort_norms["trade_followup_rate"][features.trade_followup_rate]
        + 0.20 * cohort_norms["growth_board_ratio"][features.growth_board_ratio]
    )

    if (
        features.growth_board_ratio >= 0.45
        or (features.trade_followup_rate >= 0.60 and features.hotspot_ratio >= 0.28)
        or (intraday_share >= 0.40 and features.growth_board_ratio >= 0.25)
    ):
        value = "激进"
    elif (
        features.growth_board_ratio <= 0.10
        and features.trade_followup_rate <= 0.12
        and features.hotspot_ratio <= 0.20
    ):
        value = "保守"
    else:
        value = "平衡"
    reason = (
        f"该标签是基于高波动板块关注占比、盘中盯盘强度、热点参与度和信号后交易跟进率做的弱代理推断，"
        f"其中成长/高波动股票关注占比{features.growth_board_ratio:.1%}，热点内容占比{features.hotspot_ratio:.1%}。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["风险行为倾向"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence_from_score(0.50 + score * 0.24, floor=0.50, ceiling=0.78),
        evidence={
            "growth_board_ratio": round(features.growth_board_ratio, 4),
            "hotspot_ratio": round(features.hotspot_ratio, 4),
            "trade_followup_rate": round(features.trade_followup_rate, 4),
            "intraday_share": round(intraday_share, 4),
        },
    )


def classify_content_depth(features: UserFeatures) -> LabelResult:
    score = features.content_depth_score
    if score < 0.22:
        value = "快读型"
    elif score < 0.42:
        value = "摘要型"
    else:
        value = "深读型"
    reason = (
        f"深度阅读代理分数{score:.2f}，其中停留/时长类事件{features.action_counts['stay_like']}次，"
        f"详情/F10/评论等深度行为{features.action_counts['deep_like']}次，"
        f"展示类事件{features.action_counts['show_like']}次。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["内容深度偏好"],
        assignment_reason=reason,
        data_status="proxy",
        confidence=confidence_from_score(0.56 + min(0.24, score * 0.45), floor=0.56, ceiling=0.84),
        evidence={
            "content_depth_score": round(score, 4),
            "stay_like": features.action_counts["stay_like"],
            "deep_like": features.action_counts["deep_like"],
            "show_like": features.action_counts["show_like"],
        },
    )


def classify_theme_preference(features: UserFeatures) -> LabelResult:
    if not features.theme_counts:
        return insufficient_label(
            "内容主题偏好",
            "当前用户缺少足够的主题类内容消费埋点，无法判断偏好主题。",
            {"theme_counts": {}},
        )

    ordered = features.theme_counts.most_common()
    top_theme, top_count = ordered[0]
    second_count = ordered[1][1] if len(ordered) > 1 else 0
    total = sum(features.theme_counts.values())
    if top_theme == "复盘" and features.after_close_ratio >= 0.18:
        value = "复盘"
    elif top_theme == "板块":
        value = "板块"
    elif top_theme == "宏观":
        value = "宏观"
    elif top_theme == "策略":
        value = "策略"
    elif top_theme == "财报":
        value = "财报"
    elif top_theme == "公告":
        value = "公告"
    else:
        value = "个股"
    if second_count > 0 and safe_ratio(top_count, second_count) < 1.15 and value == "个股":
        value = "复盘" if features.theme_counts["复盘"] >= second_count else "个股"
    reason = (
        f"主题事件中，{top_theme}相关{top_count}次，第二高主题{ordered[1][0] if len(ordered) > 1 else '无'}相关{second_count}次。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["内容主题偏好"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(
            0.58 + min(0.22, safe_ratio(abs(top_count - second_count), max(total, 1)) * 1.5)
        ),
        evidence={
            "theme_counts": dict(features.theme_counts),
            "top_theme_share": round(safe_ratio(top_count, total), 4),
        },
    )


def classify_format_preference(features: UserFeatures) -> LabelResult:
    video_count = features.format_counts["视频型"]
    live_count = features.format_counts["直播型"]
    audio_count = features.format_counts["音频摘要型"]
    text_count = features.format_counts["图文型"]

    if audio_count > max(video_count, live_count, text_count):
        value = "音频摘要型"
    elif live_count > max(video_count, audio_count, text_count):
        value = "直播型"
    elif video_count > max(live_count, audio_count, text_count) and video_count >= 8:
        value = "视频型"
    else:
        value = "图文型"

    reason = (
        f"图文相关内容事件{text_count}次，视频{video_count}次，直播{live_count}次，音频{audio_count}次。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["内容形式偏好"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(
            0.60 + min(0.20, safe_ratio(max(text_count, video_count, live_count, audio_count), max(text_count + video_count + live_count + audio_count, 1)) * 0.3)
        ),
        evidence={
            "format_counts": dict(features.format_counts),
        },
    )


def classify_timeliness_preference(features: UserFeatures) -> LabelResult:
    intraday_share = safe_ratio(features.module_counts["intraday"], max(features.total_events, 1))
    periodic_score = features.module_counts["fundamental"] + 0.5 * features.action_counts["deep_like"]
    review_score = features.review_event_count + features.after_close_ratio * features.total_events
    if features.after_close_ratio >= 0.30 and review_score >= max(periodic_score, 80):
        value = "盘后复盘型"
    elif features.module_counts["fundamental"] >= 180 and features.after_close_ratio >= 0.12:
        value = "周期策略型"
    elif intraday_share >= 0.28 and features.trading_hours_ratio >= 0.78:
        value = "实时型"
    else:
        value = "日内汇总型"
    reason = (
        f"分时/K线事件占比{intraday_share:.1%}，"
        f"15点后访问占比{features.after_close_ratio:.1%}，"
        f"复盘相关事件{features.review_event_count}次，基本面相关模块{features.module_counts['fundamental']}次。"
    )
    return LabelResult(
        label_value=value,
        business_reason=LABEL_BUSINESS_REASONS["信息时效偏好"],
        assignment_reason=reason,
        data_status="direct",
        confidence=confidence_from_score(0.58 + max(intraday_share, features.after_close_ratio) * 0.24),
        evidence={
            "intraday_share": round(intraday_share, 4),
            "after_close_ratio": round(features.after_close_ratio, 4),
            "review_event_count": features.review_event_count,
            "fundamental_count": features.module_counts["fundamental"],
        },
    )


def build_labels(features: UserFeatures, cohort_norms: dict[str, dict[float, float]]) -> dict[str, LabelResult]:
    labels: dict[str, LabelResult] = {}
    labels["用户活跃等级"] = classify_active_level(features, cohort_norms)
    labels["盘中关注度"] = classify_intraday_attention(features)
    labels["市场关注强度"] = classify_market_attention(features, cohort_norms)
    labels["交易周期偏好"] = classify_trade_cycle(features)
    labels["交易反应速度"] = classify_reaction_speed(features, cohort_norms)
    labels["仓位风格"] = classify_position_style(features)
    labels["换手风格"] = classify_turnover_style(features)
    labels["盈亏处置风格"] = classify_pnl_disposition(features)
    labels["决策依据偏好"] = classify_decision_preference(features)
    labels["热点参与倾向"] = classify_hotspot_tendency(features, cohort_norms)
    labels["推荐触发敏感度"] = classify_recommendation_sensitivity(features)
    labels["风险行为倾向"] = classify_risk_tendency(features, cohort_norms)
    labels["内容深度偏好"] = classify_content_depth(features)
    labels["内容主题偏好"] = classify_theme_preference(features)
    labels["内容形式偏好"] = classify_format_preference(features)
    labels["信息时效偏好"] = classify_timeliness_preference(features)
    return labels


def build_cohort_norms(features_list: list[UserFeatures]) -> dict[str, dict[float, float]]:
    return {
        "active_days_ratio": minmax_map(
            [safe_ratio(item.active_days, item.total_window_days) for item in features_list]
        ),
        "events_per_active_day": minmax_map([item.events_per_active_day for item in features_list]),
        "sessions_per_active_day": minmax_map([item.sessions_per_active_day for item in features_list]),
        "avg_session_minutes": minmax_map([item.avg_session_minutes for item in features_list]),
        "market_attention_per_day": minmax_map([item.market_attention_per_day for item in features_list]),
        "trade_followup_rate": minmax_map([item.trade_followup_rate for item in features_list]),
        "median_signal_to_trade_min": minmax_map(
            [item.median_signal_to_trade_min or 60.0 for item in features_list]
        ),
        "hotspot_ratio": minmax_map([item.hotspot_ratio for item in features_list]),
        "growth_board_ratio": minmax_map([item.growth_board_ratio for item in features_list]),
        "intraday_share": minmax_map(
            [safe_ratio(item.module_counts["intraday"], max(item.total_events, 1)) for item in features_list]
        ),
    }


def flatten_for_csv(record: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "user_id": record["user_id"],
        "total_events": record["summary"]["total_events"],
        "active_days": record["summary"]["active_days"],
        "sessions": record["summary"]["sessions"],
        "events_per_active_day": record["summary"]["events_per_active_day"],
        "avg_session_minutes": record["summary"]["avg_session_minutes"],
        "top_stock_1": record["summary"]["top_stocks"][0][0] if record["summary"]["top_stocks"] else "",
        "top_stock_1_count": record["summary"]["top_stocks"][0][1] if record["summary"]["top_stocks"] else "",
        "top_modules": " | ".join(
            f"{module}:{count}" for module, count in record["summary"]["top_modules"]
        ),
    }
    for label_name, label_payload in record["labels"].items():
        row[f"{label_name}_label"] = label_payload["label_value"]
        row[f"{label_name}_status"] = label_payload["data_status"]
        row[f"{label_name}_confidence"] = label_payload["confidence"]
        row[f"{label_name}_reason"] = label_payload["assignment_reason"]
    return row


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_json = Path(args.output_json).resolve()
    output_csv = Path(args.output_csv).resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    user_events: dict[str, list[Event]] = {}
    global_dates: list[datetime] = []
    for path in sorted(input_dir.glob("*.txt")):
        events = load_events(path)
        if not events:
            continue
        user_id = path.stem
        user_events[user_id] = events
        global_dates.extend(event.timestamp for event in events)

    if not user_events:
        raise RuntimeError(f"No valid event files found under {input_dir}")

    window_start = min(global_dates).date()
    window_end = max(global_dates).date()
    total_window_days = (window_end - window_start).days + 1

    feature_list = [
        compute_features(user_id, events, total_window_days)
        for user_id, events in sorted(user_events.items())
    ]
    cohort_norms = build_cohort_norms(feature_list)

    records: list[dict[str, Any]] = []
    for features in feature_list:
        labels = build_labels(features, cohort_norms)
        records.append(
            {
                "user_id": features.user_id,
                "window": {
                    "start": window_start.isoformat(),
                    "end": window_end.isoformat(),
                    "deduplicated": True,
                },
                "summary": {
                    "total_events": features.total_events,
                    "active_days": features.active_days,
                    "sessions": features.sessions,
                    "events_per_active_day": round(features.events_per_active_day, 2),
                    "avg_session_minutes": round(features.avg_session_minutes, 2),
                    "top_modules": features.top_modules,
                    "top_stocks": features.top_stocks,
                },
                "labels": {name: payload.as_dict() for name, payload in labels.items()},
            }
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)

    csv_rows = [flatten_for_csv(record) for record in records]
    fieldnames = list(csv_rows[0].keys())
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(
        json.dumps(
            {
                "users": len(records),
                "window_start": window_start.isoformat(),
                "window_end": window_end.isoformat(),
                "output_json": str(output_json),
                "output_csv": str(output_csv),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
