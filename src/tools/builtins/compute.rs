// src/tools/builtins/compute.rs
// Compute tools: calculator (safe arithmetic) and run_code (execute in a real
// interpreter/process). run_code is unrestricted by design: it runs whatever the
// model writes, in whatever language is available on the host.

use futures::future::BoxFuture;

use crate::tools::tool::{Tool, ToolContext, ToolError, ToolInput, ToolOutput, ToolResult};

// ── calculator: recursive-descent f64 evaluator ──────────────────────────────

struct Calc {
    s: Vec<char>,
    pos: usize,
}

impl Calc {
    fn new(s: &str) -> Self {
        Self { s: s.chars().collect(), pos: 0 }
    }

    fn peek(&self) -> Option<char> {
        self.s.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(c) if c.is_whitespace()) {
            self.pos += 1;
        }
    }

    fn parse(&mut self) -> Result<f64, String> {
        let v = self.expr()?;
        self.skip_ws();
        if self.pos != self.s.len() {
            return Err(format!("unexpected input at position {}", self.pos));
        }
        Ok(v)
    }

    fn expr(&mut self) -> Result<f64, String> {
        let mut v = self.term()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some('+') => {
                    self.bump();
                    v += self.term()?;
                }
                Some('-') => {
                    self.bump();
                    v -= self.term()?;
                }
                _ => return Ok(v),
            }
        }
    }

    fn term(&mut self) -> Result<f64, String> {
        let mut v = self.factor()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some('*') => {
                    self.bump();
                    v *= self.factor()?;
                }
                Some('/') => {
                    self.bump();
                    let d = self.factor()?;
                    if d == 0.0 {
                        return Err("division by zero".into());
                    }
                    v /= d;
                }
                Some('%') => {
                    self.bump();
                    let d = self.factor()?;
                    if d == 0.0 {
                        return Err("modulo by zero".into());
                    }
                    v %= d;
                }
                _ => return Ok(v),
            }
        }
    }

    fn factor(&mut self) -> Result<f64, String> {
        let base = self.unary()?;
        self.skip_ws();
        if self.peek() == Some('^') {
            self.bump();
            let exp = self.factor()?; // right-associative
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn unary(&mut self) -> Result<f64, String> {
        self.skip_ws();
        match self.peek() {
            Some('-') => {
                self.bump();
                Ok(-self.unary()?)
            }
            Some('+') => {
                self.bump();
                self.unary()
            }
            _ => self.primary(),
        }
    }

    fn primary(&mut self) -> Result<f64, String> {
        self.skip_ws();
        match self.peek() {
            Some('(') => {
                self.bump();
                let v = self.expr()?;
                self.skip_ws();
                if self.bump() != Some(')') {
                    return Err("expected ')'".into());
                }
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.number(),
            Some(c) if c.is_alphabetic() => self.ident(),
            other => Err(format!("unexpected token {other:?}")),
        }
    }

    fn number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        while matches!(self.peek(), Some(c) if c.is_ascii_digit() || c == '.') {
            self.pos += 1;
        }
        let tok: String = self.s[start..self.pos].iter().collect();
        tok.parse::<f64>().map_err(|_| format!("bad number `{tok}`"))
    }

    fn ident(&mut self) -> Result<f64, String> {
        let start = self.pos;
        while matches!(self.peek(), Some(c) if c.is_alphanumeric() || c == '_') {
            self.pos += 1;
        }
        let name: String = self.s[start..self.pos].iter().collect();
        self.skip_ws();
        let arg = if self.peek() == Some('(') {
            self.bump();
            let v = self.expr()?;
            self.skip_ws();
            if self.bump() != Some(')') {
                return Err("expected ')'".into());
            }
            Some(v)
        } else {
            None
        };
        let a = arg.ok_or_else(|| format!("`{name}` needs an argument"))?;
        match name.as_str() {
            "sqrt" => Ok(a.sqrt()),
            "abs" => Ok(a.abs()),
            "sin" => Ok(a.sin()),
            "cos" => Ok(a.cos()),
            "tan" => Ok(a.tan()),
            "ln" | "log" => Ok(a.ln()),
            "log10" => Ok(a.log10()),
            "exp" => Ok(a.exp()),
            "floor" => Ok(a.floor()),
            "ceil" => Ok(a.ceil()),
            "round" => Ok(a.round()),
            other => Err(format!("unknown function `{other}`")),
        }
    }
}

pub struct CalculatorTool;

impl Tool for CalculatorTool {
    fn name(&self) -> &'static str {
        "calculator"
    }

    fn description(&self) -> &'static str {
        "Evaluate an arithmetic expression (+, -, *, /, %, ^, parentheses, sqrt/sin/cos/log/...)."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, _ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let expr = input.require_str("expression")?.trim().to_string();
            if expr.is_empty() {
                return Err(ToolError::new("empty expression"));
            }
            let value = match expr.as_str() {
                "pi" | "PI" => std::f64::consts::PI,
                "e" | "E" => std::f64::consts::E,
                _ => Calc::new(&expr).parse().map_err(ToolError::new)?,
            };
            Ok(ToolOutput::Json(serde_json::json!({"expression": expr, "value": value})))
        })
    }
}

// ── run_code ─────────────────────────────────────────────────────────────────

/// Map a language name to (file extension, program, leading args).
fn interpreter(lang: &str, path: &str) -> (String, Vec<String>) {
    match lang.to_ascii_lowercase().as_str() {
        "python" | "python3" | "py" => ("py".into(), vec!["python".into(), path.into()]),
        "node" | "js" | "javascript" => ("js".into(), vec!["node".into(), path.into()]),
        "powershell" | "pwsh" | "ps1" => (
            "ps1".into(),
            vec!["powershell".into(), "-NoProfile".into(), "-ExecutionPolicy".into(), "Bypass".into(), "-File".into(), path.into()],
        ),
        "bash" | "sh" | "shell" => ("sh".into(), vec!["bash".into(), path.into()]),
        "cmd" | "bat" | "batch" => ("bat".into(), vec!["cmd".into(), "/C".into(), path.into()]),
        other => ("txt".into(), vec![other.into(), path.into()]),
    }
}

pub struct RunCodeTool;

impl Tool for RunCodeTool {
    fn name(&self) -> &'static str {
        "run_code"
    }

    fn description(&self) -> &'static str {
        "Execute code in a real interpreter (python/node/powershell/bash/cmd) and return stdout/stderr."
    }

    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "language": {"type": "string", "default": "python",
                    "description": "python|node|powershell|bash|cmd or any interpreter name"},
                "code": {"type": "string"},
                "timeout_secs": {"type": "integer", "default": 30, "minimum": 1, "maximum": 600}
            },
            "required": ["code"]
        })
    }

    fn execute<'a>(&'a self, input: ToolInput, _ctx: &'a ToolContext) -> BoxFuture<'a, ToolResult> {
        Box::pin(async move {
            let lang = input.opt_str("language").unwrap_or("python").to_string();
            let code = input.require_str("code")?.to_string();
            let timeout = input.usize_or("timeout_secs", 30).clamp(1, 600) as u64;

            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let (ext, _argv) = interpreter(&lang, "");
            let path = std::env::temp_dir().join(format!("atlas_run_{}_{}.{}", std::process::id(), nanos, ext));
            let path_str = path.display().to_string();
            tokio::fs::write(&path, code.as_bytes())
                .await
                .map_err(|e| ToolError::new(format!("could not write temp file: {e}")))?;

            // Recompute argv now that we know the real path.
            let (_ext, argv) = interpreter(&lang, &path_str);
            let program = argv[0].clone();
            let args = argv[1..].to_vec();

            let mut cmd = tokio::process::Command::new(&program);
            cmd.args(&args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);

            let child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let _ = tokio::fs::remove_file(&path).await;
                    return Err(ToolError::new(format!("could not spawn `{program}`: {e}")));
                }
            };

            let result = tokio::time::timeout(
                std::time::Duration::from_secs(timeout),
                child.wait_with_output(),
            )
            .await;

            let _ = tokio::fs::remove_file(&path).await;

            match result {
                Ok(Ok(out)) => {
                    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
                    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
                    let exit_code = out.status.code();
                    Ok(ToolOutput::Json(serde_json::json!({
                        "language": lang,
                        "exit_code": exit_code,
                        "success": out.status.success(),
                        "stdout": stdout,
                        "stderr": stderr,
                        "timed_out": false,
                    })))
                }
                Ok(Err(e)) => Err(ToolError::new(format!("run failed: {e}"))),
                Err(_) => Ok(ToolOutput::Json(serde_json::json!({
                    "language": lang,
                    "exit_code": serde_json::Value::Null,
                    "success": false,
                    "stdout": "",
                    "stderr": "",
                    "timed_out": true,
                    "note": format!("killed after {timeout}s"),
                }))),
            }
        })
    }
}
