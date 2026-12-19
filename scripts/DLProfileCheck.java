// OWL 2 DL profile check with the OWL API bundled in owlready2's HermiT.jar.
// Usage: java -cp HermiT.jar:. DLProfileCheck file.owl   -> prints "inDL=<bool> violations=<n>"
import java.io.File;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.*;
import org.semanticweb.owlapi.profiles.*;
public class DLProfileCheck {
  public static void main(String[] a) throws Exception {
    OWLOntology o = OWLManager.createOWLOntologyManager().loadOntologyFromOntologyDocument(new File(a[0]));
    OWLProfileReport r = new OWL2DLProfile().checkOntology(o);
    System.out.println("inDL=" + r.isInProfile() + " violations=" + r.getViolations().size());
    for (OWLProfileViolation v : r.getViolations()) System.out.println("  " + v);
  }
}
