//! BTKF version 1. Fixed field order, little-endian words and length-prefixed UTF-8.
use super::*;

const MAGIC: &[u8] = b"BTKF\x01";
#[derive(Default)]
struct Writer(Vec<u8>);
impl Writer {
    fn text(&mut self, x: &str) {
        self.0.push(x.len() as u8);
        self.0.extend_from_slice(x.as_bytes())
    }
    fn size(&mut self, n: usize) {
        self.0.extend_from_slice(&(n as u32).to_le_bytes())
    }
    fn integer(&mut self, n: u64) {
        self.0.extend_from_slice(&n.to_le_bytes())
    }
    fn floats(&mut self, v: &[f64]) {
        for x in v {
            self.integer(x.to_bits())
        }
    }
    fn law(&mut self, p: &Law) {
        match p {
            Law::Normal(x) => {
                self.text("normal:variance");
                self.floats(&[x.mean(), x.variance()])
            }
            Law::Beta(x) => {
                self.text("beta:success-failure");
                self.floats(&[x.alpha(), x.beta()])
            }
            Law::CountRate(x) => {
                self.text("count:shape-rate");
                self.floats(&[x.shape(), x.rate()])
            }
            Law::WaitRate(x) => {
                self.text("wait:shape-rate");
                self.floats(&[x.shape(), x.rate()])
            }
            Law::LocationScale(x) => {
                self.text("nig:shape-scale");
                self.floats(&[x.mean(), x.kappa(), x.shape(), x.scale()])
            }
            Law::Categories(x) => {
                self.text("dirichlet");
                self.floats(x.alpha())
            }
            Law::VectorScale(x) => {
                self.text("niw:scale");
                self.floats(x.location());
                self.floats(&[x.kappa(), x.df()]);
                self.floats(x.scale())
            }
            Law::Vector(x) => {
                self.text("gaussian:covariance");
                self.floats(x.mean());
                self.floats(x.covariance())
            }
            Law::Student(x) => {
                self.text("student:scale");
                self.floats(&[x.location(), x.scale(), x.df()])
            }
        }
    }
    fn row(&mut self, a: &Atom) {
        self.text(&a.id);
        self.floats(&[a.power]);
        match &a.observation {
            Observation::Estimate(x) => {
                self.text("estimate");
                self.floats(&[x.mean(), x.variance()])
            }
            Observation::Binary(x) => {
                self.text("trials");
                self.integer(x.successes);
                self.integer(x.total)
            }
            Observation::Events(x) => {
                self.text("events");
                self.integer(x.events);
                self.floats(&[x.exposure])
            }
            Observation::Censored(x) => {
                self.text("censored");
                self.floats(&[*x])
            }
            Observation::Wait(x) => {
                self.text("wait");
                self.floats(&[*x])
            }
            Observation::Scalar(x) => {
                self.text("scalar");
                self.floats(&[*x])
            }
            Observation::Histogram(x) => {
                self.text("histogram");
                for &k in x {
                    self.integer(k)
                }
            }
            Observation::Linear(row) => {
                self.text("linear:variance");
                self.floats(row.features());
                self.floats(&[row.response(), row.variance()]);
            }
            Observation::Vector(x) => {
                self.text("vector");
                self.floats(x)
            }
        }
    }
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or(Error::Record)?;
        self.0 = tail;
        Ok(head)
    }
    fn text(&mut self) -> Result<&'a str> {
        let n = self.take(1)?[0] as usize;
        let s = std::str::from_utf8(self.take(n)?).map_err(|_| Error::Record)?;
        label(s)?;
        Ok(s)
    }
    fn size(&mut self, max: usize) -> Result<usize> {
        let n = u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| Error::Record)?) as usize;
        if n > max {
            return Err(Error::Limit);
        }
        Ok(n)
    }
    fn integer(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().map_err(|_| Error::Record)?,
        ))
    }
    fn float(&mut self) -> Result<f64> {
        finite(f64::from_bits(self.integer()?))
    }
    fn floats(&mut self, n: usize) -> Result<Vec<f64>> {
        (0..n).map(|_| self.float()).collect()
    }
    fn law(&mut self, d: usize) -> Result<Law> {
        Ok(match self.text()? {
            "normal:variance" => Law::Normal(Normal::new(self.float()?, self.float()?)?),
            "beta:success-failure" => Law::Beta(BetaBinomial::new(self.float()?, self.float()?)?),
            "count:shape-rate" => Law::CountRate(GammaPoisson::new(self.float()?, self.float()?)?),
            "wait:shape-rate" => {
                Law::WaitRate(GammaExponential::new(self.float()?, self.float()?)?)
            }
            "nig:shape-scale" => Law::LocationScale(NormalInverseGamma::new(
                self.float()?,
                self.float()?,
                self.float()?,
                self.float()?,
            )?),
            "dirichlet" => Law::Categories(DirichletMultinomial::new(self.floats(d)?)?),
            "niw:scale" => Law::VectorScale(NormalInverseWishart::new(
                self.floats(d)?,
                self.float()?,
                self.float()?,
                self.floats(d * d)?,
            )?),
            "gaussian:covariance" => {
                Law::Vector(Gaussian::new(self.floats(d)?, self.floats(d * d)?)?)
            }
            "student:scale" => {
                Law::Student(StudentT::new(self.float()?, self.float()?, self.float()?)?)
            }
            _ => return Err(Error::Record),
        })
    }
    fn row(&mut self, d: usize) -> Result<Atom> {
        let id = self.text()?.into();
        let power = unit(self.float()?)?;
        let observation = match self.text()? {
            "estimate" => Observation::Estimate(Normal::new(self.float()?, self.float()?)?),
            "trials" => Observation::Binary(Trials {
                successes: self.integer()?,
                total: self.integer()?,
            }),
            "events" => Observation::Events(Count {
                events: self.integer()?,
                exposure: self.float()?,
            }),
            "censored" => Observation::Censored(self.float()?),
            "wait" => Observation::Wait(self.float()?),
            "scalar" => Observation::Scalar(self.float()?),
            "histogram" => {
                Observation::Histogram((0..d).map(|_| self.integer()).collect::<Result<_>>()?)
            }
            "linear:variance" => Observation::Linear(regression::RegressionRow::new(
                self.floats(d)?,
                self.float()?,
                self.float()?,
            )?),
            "vector" => Observation::Vector(self.floats(d)?),
            _ => return Err(Error::Record),
        };
        Ok(Atom {
            id,
            power,
            observation,
        })
    }
}
impl Fit {
    /// Encode BTKF v1, including original observations if the fit is replayable.
    /// Use [Fit::external] to deliberately strip evidence before export.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Writer(MAGIC.to_vec());
        out.text(&self.coords.latent);
        out.text(&self.coords.unit);
        out.size(self.coords.axes.len());
        for axis in &self.coords.axes {
            out.text(axis)
        }
        out.law(&self.law);
        if let Some(h) = &self.history {
            out.0.push(1);
            out.text(&h.baseline_id);
            out.law(&h.baseline);
            out.size(h.assumptions.len());
            for s in &h.assumptions {
                out.text(s)
            }
            out.size(h.atoms.len());
            for a in &h.atoms {
                out.row(a);
                if out.0.len() > MAX_BYTES {
                    return Err(Error::Limit);
                }
            }
        } else {
            out.0.push(0)
        }
        Ok(out.0)
    }
    /// Validate a record against an independently specified coordinate contract.
    /// Replayable imports must reproduce the encoded posterior exactly.
    pub fn decode(bytes: &[u8], expected: &Coordinates) -> Result<Self> {
        if bytes.len() > MAX_BYTES {
            return Err(Error::Limit);
        }
        expected.validate()?;
        let mut r = Reader(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return Err(Error::Record);
        }
        let latent = r.text()?.into();
        let unit = r.text()?.into();
        let d = r.size(MAX_AXES)?;
        let axes = (0..d)
            .map(|_| r.text().map(str::to_owned))
            .collect::<Result<_>>()?;
        let coords = Coordinates { latent, unit, axes };
        if coords != *expected {
            return Err(Error::Incompatible);
        }
        let law = r.law(d)?;
        law.validate(&coords)?;
        let history = match r.take(1)?[0] {
            0 => None,
            1 => {
                let baseline_id = r.text()?.into();
                let baseline = r.law(d)?;
                let assumptions = (0..r.size(MAX_ROWS)?)
                    .map(|_| r.text().map(str::to_owned))
                    .collect::<Result<_>>()?;
                let atoms = (0..r.size(MAX_ROWS)?)
                    .map(|_| r.row(d))
                    .collect::<Result<_>>()?;
                Some(History {
                    baseline_id,
                    baseline,
                    assumptions,
                    atoms,
                })
            }
            _ => return Err(Error::Record),
        };
        if !r.0.is_empty() {
            return Err(Error::Record);
        }
        if let Some(h) = history {
            let fit = Self::replay(coords, h)?;
            if fit.law != law {
                return Err(Error::ReplayMismatch);
            }
            Ok(fit)
        } else {
            Self::external(coords, law)
        }
    }
}
