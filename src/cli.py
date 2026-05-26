"""CLI主命令 - 影像AI报告优先审核触发器命令行工具。

提供：
- scan：扫描指定文件夹并触发交叉验证流程
- list：查看工单队列
- export：导出报告
- review：复核工单
"""

import json
import logging
import sys
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from typing_extensions import Annotated

# 设置项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dicom_reader import DicomScanner, DicomMetadataReader
from src.ai_report_parser import AiReportBatchLoader, ReportMapper
from src.lesion_detector_sim import LesionDetectorSimulator
from src.cross_validator import CrossValidator
from src.priority_scorer import PriorityScorer
from src.workorder_generator import WorkorderGenerator, AuditLogger
from src.workorder_generator import Workorder

app = typer.Typer(
    name="radic-report-triage-ai",
    help="影像AI报告优先审核触发器 - 对PACS影像AI报告与独立病灶检测模型结果进行交叉验证",
    add_completion=False,
)

console = Console()

# 状态枚举
class WorkorderStatus(str, Enum):
    PENDING = "pending"
    REVIEWED = "reviewed"
    ALL = "all"

# 日志配置
def setup_logging(verbose: bool = False) -> None:
    """配置日志系统

    Args:
        verbose: 是否输出详细日志
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@app.command()
def scan(
    dicom_folder: Annotated[str, typer.Option("--dicom-folder", "-d", help="DICOM影像文件夹路径")],
    report_folder: Annotated[str, typer.Option("--report-folder", "-r", help="AI报告JSON文件夹路径")],
    output: Annotated[str, typer.Option("--output", "-o", help="工单输出路径")] = "data/output/workorders.json",
    lesion_sim: Annotated[bool, typer.Option("--lesion-sim/--no-lesion-sim", help="使用病灶模拟器")] = True,
    onnx_model: Annotated[Optional[str], typer.Option("--onnx-model", help="ONNX模型路径（可选）")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="输出详细日志")] = False,
) -> None:
    """扫描指定文件夹，触发交叉验证流程，生成待复核工单。

    示例：
        radic scan -d ./data/dicoms -r ./data/reports -o ./output/workorders.json
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    dicom_path = Path(dicom_folder)
    report_path = Path(report_folder)
    output_path = Path(output)

    # 参数校验
    if not dicom_path.exists():
        console.print(f"[red]错误：DICOM文件夹不存在: {dicom_folder}[/red]")
        raise typer.Exit(code=1)

    if not report_path.exists():
        console.print(f"[red]错误：报告文件夹不存在: {report_folder}[/red]")
        raise typer.Exit(code=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:

            # Step 1: 扫描DICOM文件
            task_scan = progress.add_task("[cyan]扫描DICOM文件...", total=None)
            scanner = DicomScanner()
            dicom_files = scanner.scan_folder(str(dicom_path))
            progress.update(task_scan, completed=1, total=len(dicom_files))

            if not dicom_files:
                console.print("[yellow]警告：未找到任何DICOM文件[/yellow]")
                raise typer.Exit(code=0)

            console.print(f"[green]找到 {len(dicom_files)} 个DICOM文件[/green]")

            # Step 2: 读取DICOM元数据
            task_metadata = progress.add_task("[cyan]读取DICOM元数据...", total=len(dicom_files))
            metadata_reader = DicomMetadataReader()
            dicom_series = {}

            for dicom_file in dicom_files:
                try:
                    metadata = metadata_reader.read_metadata(dicom_file)
                    if metadata:
                        series_uid = metadata.get("series_uid", "unknown")
                        if series_uid not in dicom_series:
                            dicom_series[series_uid] = []
                        dicom_series[series_uid].append(metadata)
                except Exception as e:
                    logger.debug(f"读取DICOM元数据失败 {dicom_file}: {e}")
                progress.advance(task_metadata)

            console.print(f"[green]读取 {len(dicom_series)} 个影像系列[/green]")

            # Step 3: 加载AI报告
            task_reports = progress.add_task("[cyan]加载AI报告...", total=None)
            report_loader = AiReportBatchLoader()
            ai_reports = report_loader.load_folder(str(report_path))
            progress.update(task_reports, completed=1, total=len(ai_reports))

            if not ai_reports:
                console.print("[yellow]警告：未找到任何AI报告[/yellow]")
                raise typer.Exit(code=0)

            console.print(f"[green]加载 {len(ai_reports)} 份AI报告[/green]")

            # Step 4: 关联AI报告与DICOM
            task_map = progress.add_task("[cyan]关联AI报告与影像...", total=len(ai_reports))
            report_mapper = ReportMapper()
            report_mapper.map_reports_to_series(ai_reports, list(dicom_series.values()))
            progress.advance(task_map, len(ai_reports))

            # Step 5: 病灶检测
            task_lesion = progress.add_task("[cyan]执行病灶检测...", total=len(dicom_files))
            detector = LesionDetectorSimulator(
                seed=42,
                model_path=onnx_model,
            )

            lesion_results = []
            for dicom_file in dicom_files:
                try:
                    result = detector.detect(dicom_file)
                    lesion_results.append(result)
                except Exception as e:
                    logger.debug(f"病灶检测失败 {dicom_file}: {e}")
                progress.advance(task_lesion)

            console.print(f"[green]完成 {len(lesion_results)} 个病灶检测[/green]")

            # Step 6: 交叉验证
            task_validate = progress.add_task("[cyan]执行交叉验证...", total=len(ai_reports))
            validator = CrossValidator()
            validation_results = []

            for report in ai_reports:
                # 查找对应的病灶结果
                matching_lesions = [
                    lr for lr in lesion_results
                    if lr.study_uid == report.study_uid
                ]

                for lesion in matching_lesions:
                    result = validator.validate_pair(report, lesion)
                    if result.is_mismatch:
                        validation_results.append(result)

                progress.advance(task_validate)

            console.print(f"[green]发现 {len(validation_results)} 例不一致[/green]")

            # Step 7: 优先级评分
            task_priority = progress.add_task("[cyan]计算优先级...", total=len(validation_results))
            scorer = PriorityScorer()
            priorities = []

            for vr in validation_results:
                priority = scorer.calculate(vr)
                priorities.append(priority)
                progress.advance(task_priority)

            # Step 8: 生成工单
            task_workorder = progress.add_task("[cyan]生成工单...", total=1)
            generator = WorkorderGenerator()
            workorders = generator.generate_batch(validation_results, priorities)

            if workorders:
                # 保存工单
                success = generator.save_to_json(workorders, str(output_path))
                if success:
                    console.print(f"[green]工单已保存至: {output_path}[/green]")
                else:
                    console.print("[red]工单保存失败[/red]")

                # 记录到差异台账
                audit_logger = AuditLogger()
                ledger_path = str(output_path).replace(".json", "_ledger.jsonl")
                for wo, vr in zip(workorders, validation_results):
                    entry = audit_logger.log_difference(vr, wo)
                    audit_logger.append_to_ledger(entry, ledger_path)

                console.print(f"[green]差异台账已保存至: {ledger_path}[/green]")

                # 统计信息
                stats = validator.get_mismatch_stats(validation_results)
                console.print("\n[bold]统计信息[/bold]")
                table = Table(show_header=True, header_style="bold magenta")
                table.add_column("类型", style="cyan")
                table.add_column("数量", style="yellow")

                table.add_row("不一致总数", str(stats["total_mismatches"]))
                table.add_row("AI正常但发现病灶", str(stats["normal_with_lesion"]))
                table.add_row("AI异常但未见病灶", str(stats["abnormal_without_lesion"]))
                table.add_row("置信度不匹配", str(stats["confidence_mismatch"]))
                table.add_row("高严重程度", str(stats["high_severity"]))
                table.add_row("中严重程度", str(stats["medium_severity"]))
                table.add_row("低严重程度", str(stats["low_severity"]))

                console.print(table)
            else:
                console.print("[green]未发现不一致案例，无需生成工单[/green]")

            progress.update(task_workorder, completed=1)
            console.print("\n[bold green]扫描完成！[/bold green]")

    except Exception as e:
        console.print(f"[red]错误：{e}[/red]")
        if verbose:
            raise
        raise typer.Exit(code=1)


@app.command()
def list(
    status: Annotated[
        str,
        typer.Option("--status", "-s", help="筛选状态: pending/reviewed/all")
    ] = "all",
    limit: Annotated[int, typer.Option("--limit", "-l", help="限制返回数量")] = 50,
    output: Annotated[str, typer.Option("--output", "-o", help="工单文件路径")] = "data/output/workorders.json",
    color: Annotated[bool, typer.Option("--color/--no-color", help="彩色输出")] = True,
) -> None:
    """查看工单队列。

    示例：
        radic list -s pending -l 10
        radic list -o ./workorders.json
    """
    output_path = Path(output)

    if not output_path.exists():
        console.print(f"[red]错误：工单文件不存在: {output}[/red]")
        raise typer.Exit(code=1)

    try:
        with open(output_path, "r", encoding="utf-8") as f:
            workorders = json.load(f)

        # 过滤状态
        if status != "all":
            workorders = [wo for wo in workorders if wo.get("status", "pending") == status]

        # 限制数量
        workorders = workorders[:limit]

        if not workorders:
            console.print("[yellow]没有符合条件的工单[/yellow]")
            return

        # 创建表格
        table = Table(show_header=True, header_style="bold magenta", box=None)
        table.add_column("工单ID", style="cyan")
        table.add_column("patient_id", style="white")
        table.add_column("优先级", style="yellow")
        table.add_column("状态", style="green")
        table.add_column("创建时间", style="white")

        for wo in workorders:
            priority = wo.get("priority_score", 0)
            priority_str = f"[red]高[/red]" if priority >= 7 else f"[yellow]中[/yellow]" if priority >= 4 else f"[green]低[/green]"
            status_str = wo.get("status", "pending")
            status_colored = f"[green]{status_str}[/green]" if status_str == "reviewed" else f"[yellow]{status_str}[/yellow]"

            table.add_row(
                wo.get("workorder_id", "N/A")[:8],
                wo.get("patient_id", "N/A"),
                priority_str,
                status_colored,
                wo.get("created_at", "N/A")[:19],
            )

        console.print(table)
        console.print(f"\n[dim]共 {len(workorders)} 条工单[/dim]")

    except json.JSONDecodeError:
        console.print("[red]错误：工单文件格式错误[/red]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[red]错误：{e}[/red]")
        raise typer.Exit(code=1)


@app.command()
def export(
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="导出格式: json/csv/jsonl")
    ] = "json",
    output: Annotated[str, typer.Option("--output", "-o", help="输出文件路径")] = "data/output/export.json",
    input: Annotated[str, typer.Option("--input", "-i", help="输入工单文件路径")] = "data/output/workorders.json",
) -> None:
    """导出售侧报告。

    示例：
        radic export -f csv -o ./report.csv
        radic export -f jsonl -o ./audit.jsonl
    """
    import csv
    from src.workorder_generator import AuditLogger

    input_path = Path(input)
    output_path = Path(output)

    if not input_path.exists():
        console.print(f"[red]错误：输入文件不存在: {input}[/red]")
        raise typer.Exit(code=1)

    try:
        with open(input_path, "r", encoding="utf-8") as f:
            workorders = json.load(f)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(workorders, f, ensure_ascii=False, indent=2)
            console.print(f"[green]JSON已导出至: {output_path}[/green]")

        elif format == "csv":
            if not workorders:
                console.print("[yellow]没有工单可导出[/yellow]")
                return
            fieldnames = ["workorder_id", "patient_id", "study_uid", "ai_conclusion",
                         "lesion_summary", "priority_score", "priority_level",
                         "status", "created_at"]
            with open(output_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for wo in workorders:
                    row = {k: wo.get(k, "") for k in fieldnames}
                    writer.writerow(row)
            console.print(f"[green]CSV已导出至: {output_path}[/green]")

        elif format == "jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for wo in workorders:
                    f.write(json.dumps(wo, ensure_ascii=False) + "\n")
            console.print(f"[green]JSONL已导出至: {output_path}[/green]")

        else:
            console.print(f"[red]错误：不支持的格式: {format}[/red]")
            raise typer.Exit(code=1)

    except Exception as e:
        console.print(f"[red]错误：{e}[/red]")
        raise typer.Exit(code=1)


@app.command()
def review(
    workorder_id: Annotated[str, typer.Argument(help="工单ID（完整或前8位）")],
    accept: Annotated[bool, typer.Option("--accept/--reject", "-a/-r", help="接受或拒绝工单")] = True,
    notes: Annotated[str, typer.Option("--notes", "-n", help="复核备注")] = "",
    output: Annotated[str, typer.Option("--output", "-o", help="工单文件路径")] = "data/output/workorders.json",
) -> None:
    """复核工单（接受或拒绝）。

    示例：
        radic review 550e8400-e29b -a -n "AI误报，已确认无病灶"
        radic review 550e8400-e29b -r -n "确认病灶存在，上报"
    """
    import uuid

    output_path = Path(output)

    if not output_path.exists():
        console.print(f"[red]错误：工单文件不存在: {output}[/red]")
        raise typer.Exit(code=1)

    try:
        with open(output_path, "r", encoding="utf-8") as f:
            workorders = json.load(f)

        # 查找工单
        found = False
        for wo in workorders:
            wo_id = wo.get("workorder_id", "")
            if wo_id == workorder_id or wo_id[:8] == workorder_id:
                found = True
                wo["status"] = "reviewed"
                wo["review_decision"] = "accept" if accept else "reject"
                wo["review_notes"] = notes
                wo["reviewed_at"] = datetime.now().isoformat()
                break

        if not found:
            console.print(f"[red]错误：找不到工单: {workorder_id}[/red]")
            raise typer.Exit(code=1)

        # 保存更新
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(workorders, f, ensure_ascii=False, indent=2)

        decision = "接受" if accept else "拒绝"
        console.print(f"[green]工单 {workorder_id[:8]} 已{decision}[/green]")
        if notes:
            console.print(f"[dim]备注：{notes}[/dim]")

    except Exception as e:
        console.print(f"[red]错误：{e}[/red]")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()