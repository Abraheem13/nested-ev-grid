// Build response_letter.docx from letter.json (made by tex2json.py) and figs/.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, AlignmentType, PageBreak, HeadingLevel,
  LevelFormat, TabStopType, Footer, PageNumber,
} = require("docx");

const HERE = __dirname;
const blocks = JSON.parse(fs.readFileSync(path.join(HERE, "letter.json"), "utf8"));
const FONT = "Times New Roman";
const PAGE_W = 11906, MARGIN = 1247;           // A4, 2.2 cm margins
const TEXT_W = PAGE_W - 2 * MARGIN;            // 9412 DXA

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function toRuns(runs, extra = {}) {
  return runs.map((r) => new TextRun({
    text: r.t, bold: r.b || extra.bold, italics: r.i || extra.italics,
    subScript: !!r.sub, superScript: !!r.sup,
    font: r.mono ? "Courier New" : FONT,
    highlight: r.hl ? "yellow" : undefined,
    size: extra.size,
  }));
}

const t = (text, o = {}) => new TextRun({ text, font: FONT, ...o });
const P = (children, o = {}) => new Paragraph({ children, spacing: { after: 120 }, ...o });

const children = [];

// ---- cover letter ------------------------------------------------------
children.push(P([t("To the Editor")], { spacing: { after: 0 } }));
children.push(P([t("IEEE Transactions on Vehicular Technology", { italics: true })], { spacing: { after: 160 } }));
children.push(P([t("Manuscript: ", { bold: true }), t("[Manuscript ID]")], { spacing: { after: 0 } }));
children.push(P([t("Title: ", { bold: true }), t("Three-Timescale Nested Control of Residential EV Charging: Learned Pricing and Dispatch With Voltage Support From Charger Reactive Power")], { spacing: { after: 0 } }));
children.push(P([t("Authors: ", { bold: true }), t("Abraheem Rashid, Faisal Iradat, Waseem Iqbal, Awais Ahmad, Fakhri Alam Khan, and Joel Rodrigues")], { spacing: { after: 360 } }));
children.push(P([t("Dear Editor,")]));
children.push(P([
  t("We thank you for the careful reading of our manuscript and for the detailed annotations. We have addressed every comment. This letter answers each comment in turn: it quotes the comment, gives our response, states where the manuscript was changed, and shows a screenshot of the revised manuscript in which the changed text is "),
  t("highlighted in yellow", { highlight: "yellow" }),
  t(". The same highlights are marked in the accompanying file "),
  t("main_highlighted.pdf", { font: "Courier New" }),
  t(". Page numbers in the comment headers refer to the annotated manuscript that we received; page numbers in the responses refer to the revised manuscript."),
], { alignment: AlignmentType.JUSTIFIED }));
children.push(P([t("Beyond the requested changes, we added three analyses that several comments asked for: a scenario with rooftop photovoltaic generation and forecast error (S8), a timescale ablation with 60-min pricing and dispatch only, and a 141-bus feeder with four times the fleet. All results in the revised manuscript are regenerated from the released code and logs. The revised manuscript remains within ten pages.")], { alignment: AlignmentType.JUSTIFIED }));
children.push(P([t("Yours sincerely,")], { spacing: { before: 240, after: 0 } }));
children.push(P([t("The authors")]));
children.push(new Paragraph({ children: [new PageBreak()] }));
children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t("Responses to the Editor’s Comments")] }));

// ---- comments ------------------------------------------------------------
const grey = { style: BorderStyle.SINGLE, size: 4, color: "787878" };
for (const b of blocks) {
  children.push(new Table({
    width: { size: TEXT_W, type: WidthType.DXA },
    columnWidths: [TEXT_W],
    rows: [new TableRow({
      cantSplit: true,
      children: [new TableCell({
        width: { size: TEXT_W, type: WidthType.DXA },
        shading: { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" },
        borders: { top: grey, bottom: grey, left: grey, right: grey },
        margins: { top: 80, bottom: 80, left: 140, right: 140 },
        children: [
          new Paragraph({
            keepNext: true,
            tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W - 300 }],
            spacing: { after: 40 },
            children: [t(`Comment ${b.n}`, { bold: true }), t("\t"), ...toRuns(b.loc, { italics: true, size: 20 })],
          }),
          new Paragraph({ children: toRuns(b.comment), spacing: { after: 0 } }),
        ],
      })],
    })],
  }));
  b.items.forEach((it, k) => {
    const next = b.items[k + 1];
    const keepNext = !!next && (next.type === "shot" || it.type === "where");
    if (it.type === "response") {
      children.push(P([t("Response. ", { bold: true }), ...toRuns(it.runs)],
        { spacing: { before: 160, after: 120 }, alignment: AlignmentType.JUSTIFIED }));
    } else if (it.type === "para") {
      children.push(P(toRuns(it.runs), { alignment: AlignmentType.JUSTIFIED }));
    } else if (it.type === "bullet") {
      children.push(new Paragraph({ numbering: { reference: "bullets", level: 0 },
        spacing: { after: 60 }, alignment: AlignmentType.JUSTIFIED, children: toRuns(it.runs) }));
    } else if (it.type === "where") {
      children.push(P([t("Change in the manuscript: ", { bold: true }), ...toRuns(it.runs)], { keepNext: true }));
    } else if (it.type === "shot") {
      const file = path.join(HERE, "figs", it.file);
      const { w, h } = pngSize(file);
      const maxW = it.wide ? 620 : 470;            // pixels at 96 dpi
      const width = maxW, height = Math.round(h * maxW / w);
      children.push(new Paragraph({
        alignment: AlignmentType.CENTER,
        keepNext,
        spacing: { before: 60, after: 160 },
        children: [new ImageRun({
          type: "png", data: fs.readFileSync(file),
          transformation: { width, height },
          outline: { type: "solidFill", solidFillType: "rgb", value: "787878" },
          altText: { title: it.file, description: `Revised manuscript, change for comment ${b.n}, highlighted in yellow`, name: it.file },
        })],
      }));
    }
  });
  children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
}

const doc = new Document({
  creator: "The authors",
  title: "Response to the Editor",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [{
      id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 30, bold: true },
      paragraph: { spacing: { before: 0, after: 240 }, keepNext: true, outlineLevel: 0 },
    }],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 },
      margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(path.join(HERE, "response_letter.docx"), buf);
  console.log("written response_letter.docx");
});
