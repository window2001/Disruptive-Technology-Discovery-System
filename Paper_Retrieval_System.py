# 对应data08.py
# 好用2.0 交叉学科版本
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import urllib.request
import xml.etree.ElementTree as ET
import csv


class ArxivApp:
    def __init__(self, master):
        self.master = master
        master.title("arXiv  论文检索系统 v2.0")

        # 领域选择（包括新增的文科类领域）
        self.categories = {
            "计算机科学": ["cs.AI", "cs.CV", "cs.LG", "cs.NE", "cs.CL"],
            "物理学": ["physics.cond-mat", "hep-th", "quant-ph", "astro-ph"],
            "数学": ["math.AC", "math.AG", "stat.ML", "math.ST"],
            "定量生物学": ["q-bio.BM", "q-bio.GN", "q-bio.QM"],
            "定量金融": ["q-fin.CP", "q-fin.EC", "q-fin.RM"],
            "统计学": ["stat.AP", "stat.CO", "stat.TH"],
            "电气工程": ["eess.SP", "eess.SY"],
            "经济学": ["econ.EM", "econ.TH"],
            "文学": ["lit.authors", "lit.genre"],
            "哲学": ["philosophy.ethics", "philosophy.logic"],
            "历史学": ["history.world", "history.us"],
            "社会学": ["soc Netzwerk", "soc.kulturelle  Praxis"],
            "语言学": ["linguistics.syntax", "linguistics.phonology"]
        }

        # GUI布局
        self.create_widgets()

    def create_widgets(self):
        # 控制面板
        control_frame = ttk.Frame(self.master, padding=10)
        control_frame.grid(row=0, column=0, sticky="ew")

        # 主领域选择
        ttk.Label(control_frame, text="选择主领域：").grid(row=0, column=0, padx=10, pady=5)
        self.main_category_var = tk.StringVar()
        self.main_category_combobox = ttk.Combobox(
            control_frame,
            textvariable=self.main_category_var,
            values=list(self.categories.keys()) + ["none"],
            state="readonly"
        )
        self.main_category_combobox.grid(row=0, column=1, padx=10, pady=5)
        self.main_category_combobox.set("none")

        # 子领域选择
        ttk.Label(control_frame, text="选择子领域：").grid(row=1, column=0, padx=10, pady=5)
        self.sub_category_var = tk.StringVar()
        self.sub_category_combobox = ttk.Combobox(
            control_frame,
            textvariable=self.sub_category_var,
            values=["none"] + [sub for subs in self.categories.values() for sub in subs],
            state="readonly"
        )
        self.sub_category_combobox.grid(row=1, column=1, padx=10, pady=5)
        self.sub_category_combobox.set("none")

        # 论文数量
        ttk.Label(control_frame, text="论文数量:").grid(row=2, column=0, padx=10, pady=5)
        self.num_entries = ttk.Spinbox(control_frame, from_=1, to=200, width=5)
        self.num_entries.grid(row=2, column=1, padx=10, pady=5)
        self.num_entries.set(10)

        # 搜索按钮
        ttk.Button(control_frame, text="搜索", command=self.search).grid(row=3, column=0, columnspan=2, padx=10,
                                                                         pady=10)

        # 结果展示
        self.tree = ttk.Treeview(self.master, columns=("title", "authors"), show="headings")
        self.tree.heading("title", text="标题")
        self.tree.heading("authors", text="作者")
        self.tree.column("title", width=400)
        self.tree.column("authors", width=200)
        self.tree.grid(row=1, column=0, sticky="nsew")

        # 保存按钮
        ttk.Button(self.master, text="保存CSV", command=self.save_csv).grid(row=2, column=0)

    def search(self):
        try:
            main_category = self.main_category_var.get()
            sub_category = self.sub_category_var.get()
            num = int(self.num_entries.get())

            query_parts = []
            if main_category != "none":
                query_parts.extend(self.categories[main_category])
            if sub_category != "none":
                query_parts.append(sub_category)

            if not query_parts:
                query = "*"
            else:
                query = "+OR+".join([f"cat:{cat}" for cat in query_parts])

            url = f"http://export.arxiv.org/api/query?search_query={query}&start=0&max_results={num}"
            with urllib.request.urlopen(url) as response:
                data = response.read().decode('utf-8')

            self.parse_results(data)
        except Exception as e:
            messagebox.showerror(" 错误", f"检索失败: {str(e)}")

    def parse_results(self, xml_data):
        root = ET.fromstring(xml_data)
        ns = {'atom': 'http://www.w3.org/2005/Atom'}

        # 清空现有数据
        for item in self.tree.get_children():
            self.tree.delete(item)

            # 存储元数据（新增summary字段）
        self.metadata = []

        for entry in root.findall('atom:entry', ns):
            title = entry.find('atom:title', ns).text.strip()
            authors = [author.find('atom:name', ns).text
                       for author in entry.findall('atom:author', ns)]
            published = entry.find('atom:published', ns).text
            doi = entry.find('atom:doi', ns).text if entry.find('atom:doi', ns) else "N/A"
            summary = entry.find('atom:summary', ns).text.strip()  # 新增字段

            self.tree.insert("", "end", values=(title, ", ".join(authors)))
            self.metadata.append({
                "Title": title,
                "Authors": "; ".join(authors),
                "Published": published,
                "DOI": doi,
                "Summary": summary,
                "URL": entry.find('atom:id', ns).text
            })

    def save_csv(self):
        if not self.metadata:
            messagebox.showwarning("  警告", "没有可保存的数据")
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV文件", "*.csv")]
        )
        if filepath:
            try:
                with open(filepath, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=self.metadata[0].keys())
                    writer.writeheader()
                    writer.writerows(self.metadata)
                messagebox.showinfo("  成功", "文件保存成功")
            except Exception as e:
                messagebox.showerror("  错误", f"保存失败: {str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ArxivApp(root)
    root.mainloop()